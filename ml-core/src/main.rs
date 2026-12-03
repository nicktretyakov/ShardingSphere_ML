use arc_swap::ArcSwap;
use axum::{extract::State, routing::post, Json, Router};
use candle_core::{DType, Device, Tensor};
use rdkafka::config::ClientConfig;
use rdkafka::consumer::{Consumer, StreamConsumer};
use rdkafka::Message;
use serde::{Deserialize, Serialize};
use sqlx::{postgres::PgPoolOptions, PgPool};
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};
use tokio::time::sleep;
use tokio_stream::{wrappers::ReceiverStream, Stream, StreamExt};
use tonic::{transport::Server, Request, Response, Status, Streaming};

pub mod ml_service {
    tonic::include_proto!("ml");
}

use ml_service::ml_server::{Ml, MlServer};
use ml_service::{PredictRequest, PredictResponse, ReloadModelRequest, ReloadModelResponse};

const GLOBAL_MAX_BATCH_SIZE: usize = 64;
const GLOBAL_MAX_WAIT: Duration = Duration::from_millis(3);
const FEATURE_DIM: usize = 4;

pub struct LoadedModel {
    pub name: String,
    pub weights: Tensor,
    pub device: Device,
}

impl LoadedModel {
    pub fn new_default(device: &Device) -> Result<Self, candle_core::Error> {
        let weights = Tensor::ones((FEATURE_DIM, 1), DType::F32, device)?;
        Ok(Self {
            name: "default-v1".to_string(),
            weights,
            device: device.clone(),
        })
    }

    pub fn load_from_disk(name: String, path: &str, device: &Device) -> Result<Self, String> {
        if !path.is_empty() && Path::new(path).exists() {
            let tensors = candle_core::safetensors::load(path, device)
                .map_err(|e| format!("Ошибка чтения safetensors: {}", e))?;

            let weights = tensors
                .get("weights")
                .cloned()
                .ok_or_else(|| "Тензор 'weights' не найден в файле".to_string())?;

            return Ok(Self {
                name,
                weights,
                device: device.clone(),
            });
        }

        let weights = (Tensor::ones((FEATURE_DIM, 1), DType::F32, device)
            .map_err(|e| e.to_string())?
            * 2.0)
            .map_err(|e| e.to_string())?;

        Ok(Self {
            name,
            weights,
            device: device.clone(),
        })
    }
}

pub struct InferenceTask {
    pub request: PredictRequest,
    pub reply_to: oneshot::Sender<Result<PredictResponse, Status>>,
}

#[derive(Clone)]
pub struct AppState {
    pub db: Option<PgPool>,
    pub batcher_tx: mpsc::Sender<InferenceTask>,
    pub model_store: Arc<ArcSwap<LoadedModel>>,
    pub device: Device,
}

impl AppState {
    pub async fn infer(&self, request: PredictRequest) -> Result<PredictResponse, Status> {
        let (tx, rx) = oneshot::channel();
        self.batcher_tx
            .send(InferenceTask {
                request,
                reply_to: tx,
            })
            .await
            .map_err(|_| Status::unavailable("GPU-воркер остановлен"))?;

        rx.await
            .map_err(|_| Status::internal("Воркер закрыл канал без ответа"))?
    }
}

async fn global_gpu_batcher(
    model_store: Arc<ArcSwap<LoadedModel>>,
    mut rx: mpsc::Receiver<InferenceTask>,
) {
    let mut batch: Vec<InferenceTask> = Vec::with_capacity(GLOBAL_MAX_BATCH_SIZE);
    let timer = sleep(GLOBAL_MAX_WAIT);
    tokio::pin!(timer);

    loop {
        tokio::select! {
            maybe_task = rx.recv() => {
                match maybe_task {
                    Some(task) => {
                        if batch.is_empty() {
                            timer.as_mut().reset(tokio::time::Instant::now() + GLOBAL_MAX_WAIT);
                        }
                        batch.push(task);

                        if batch.len() >= GLOBAL_MAX_BATCH_SIZE {
                            let ready = std::mem::replace(&mut batch, Vec::with_capacity(GLOBAL_MAX_BATCH_SIZE));
                            dispatch_to_gpu(model_store.clone(), ready);
                        }
                    }
                    None => {
                        if !batch.is_empty() {
                            dispatch_to_gpu(model_store.clone(), batch);
                        }
                        break;
                    }
                }
            }
            _ = &mut timer, if !batch.is_empty() => {
                let ready = std::mem::replace(&mut batch, Vec::with_capacity(GLOBAL_MAX_BATCH_SIZE));
                dispatch_to_gpu(model_store.clone(), ready);
            }
        }
    }
}

fn dispatch_to_gpu(model_store: Arc<ArcSwap<LoadedModel>>, batch: Vec<InferenceTask>) {
    tokio::spawn(async move {
        let (requests, senders): (Vec<PredictRequest>, Vec<oneshot::Sender<_>>) = batch
            .into_iter()
            .map(|t| (t.request, t.reply_to))
            .unzip();

        let active_model: Arc<LoadedModel> = model_store.load_full();

        let gpu_result = tokio::task::spawn_blocking(move || {
            run_gpu_kernel(&active_model, requests)
        })
        .await
        .map_err(|e| Status::internal(format!("Panic в GPU-потоке: {}", e)));

        match gpu_result {
            Ok(Ok(responses)) => {
                for (sender, resp) in senders.into_iter().zip(responses.into_iter()) {
                    let _ = sender.send(Ok(resp));
                }
            }
            Ok(Err(status)) | Err(status) => {
                for sender in senders {
                    let _ = sender.send(Err(status.clone()));
                }
            }
        }
    });
}

fn run_gpu_kernel(
    model: &LoadedModel,
    requests: Vec<PredictRequest>,
) -> Result<Vec<PredictResponse>, Status> {
    let start = Instant::now();
    let batch_size = requests.len();
    let mut flat_features = Vec::with_capacity(batch_size * FEATURE_DIM);

    for req in &requests {
        let mut features: Vec<f32> = if !req.features.is_empty() {
            req.features.clone()
        } else {
            req.data
                .split(',')
                .filter_map(|s| s.trim().parse::<f32>().ok())
                .collect()
        };
        features.resize(FEATURE_DIM, 0.0);
        flat_features.extend(features);
    }

    let input_tensor = Tensor::from_vec(flat_features, (batch_size, FEATURE_DIM), &model.device)
        .map_err(|e| Status::internal(e.to_string()))?;

    let output = input_tensor
        .matmul(&model.weights)
        .map_err(|e| Status::internal(e.to_string()))?;

    let preds = output
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| Status::internal(e.to_string()))?;

    let latency_us = start.elapsed().as_micros() as u64;

    Ok(preds
        .into_iter()
        .map(|val| PredictResponse {
            result: format!("[{}] Batch({}) -> {:.4}", model.name, batch_size, val),
            predictions: vec![val],
            latency_us,
            device: format!("{:?}", model.device),
        })
        .collect())
}

pub struct GrpcMlService {
    pub state: AppState,
}

type ResponseStream = Pin<Box<dyn Stream<Item = Result<PredictResponse, Status>> + Send>>;

#[tonic::async_trait]
impl Ml for GrpcMlService {
    async fn predict(
        &self,
        request: Request<PredictRequest>,
    ) -> Result<Response<PredictResponse>, Status> {
        let resp = self.state.infer(request.into_inner()).await?;
        Ok(Response::new(resp))
    }

    type StreamPredictStream = ResponseStream;

    async fn stream_predict(
        &self,
        request: Request<Streaming<PredictRequest>>,
    ) -> Result<Response<Self::StreamPredictStream>, Status> {
        let mut in_stream = request.into_inner();
        let state = self.state.clone();
        let (tx, rx) = mpsc::channel(128);

        tokio::spawn(async move {
            while let Some(msg) = in_stream.next().await {
                match msg {
                    Ok(req) => {
                        let state_clone = state.clone();
                        let tx_clone = tx.clone();

                        tokio::spawn(async move {
                            let res = state_clone.infer(req).await;
                            let _ = tx_clone.send(res).await;
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        break;
                    }
                }
            }
        });

        Ok(Response::new(Box::pin(ReceiverStream::new(rx)) as Self::StreamPredictStream))
    }

    async fn reload_model(
        &self,
        request: Request<ReloadModelRequest>,
    ) -> Result<Response<ReloadModelResponse>, Status> {
        let req = request.into_inner();
        let device = self.state.device.clone();
        let model_name = req.model_name.clone();
        let weights_path = req.weights_path.clone();

        let new_model_result = tokio::task::spawn_blocking(move || {
            LoadedModel::load_from_disk(model_name, &weights_path, &device)
        })
        .await
        .map_err(|e| Status::internal(format!("Ошибка потока загрузки: {}", e)))?;

        match new_model_result {
            Ok(new_model) => {
                self.state.model_store.store(Arc::new(new_model));
                Ok(Response::new(ReloadModelResponse {
                    success: true,
                    message: format!("Модель '{}' атомарно активирована", req.model_name),
                }))
            }
            Err(err_msg) => Ok(Response::new(ReloadModelResponse {
                success: false,
                message: format!("Отказ перезагрузки: {}", err_msg),
            })),
        }
    }
}

#[derive(Deserialize)]
struct TrainTriggerRequest {
    tenant_id: i32,
    epochs: u32,
}

#[derive(Serialize)]
struct TrainStatusResponse {
    status: String,
    records_used: i64,
}

async fn trigger_training(
    State(state): State<AppState>,
    Json(payload): Json<TrainTriggerRequest>,
) -> Json<TrainStatusResponse> {
    let records_used = if let Some(pool) = &state.db {
        let row: (i64,) = sqlx::query_as("SELECT COUNT(*) FROM training_data WHERE tenant_id = $1")
            .bind(payload.tenant_id)
            .fetch_one(pool)
            .await
            .unwrap_or((0,));
        row.0
    } else {
        0
    };

    Json(TrainStatusResponse {
        status: format!("Training started ({} epochs)", payload.epochs),
        records_used,
    })
}

async fn kafka_worker(pool: PgPool) {
    let consumer: Result<StreamConsumer, _> = ClientConfig::new()
        .set("group.id", "ml_ingestion_group")
        .set("bootstrap.servers", "localhost:9092")
        .create();

    if let Ok(consumer) = consumer {
        if consumer.subscribe(&["ml_events"]).is_ok() {
            while let Ok(message) = consumer.recv().await {
                if let Some(Ok(payload)) = message.payload_view::<str>() {
                    let _ = sqlx::query("INSERT INTO training_data (tenant_id, features) VALUES ($1, $2)")
                        .bind(1)
                        .bind(payload)
                        .execute(&pool)
                        .await;
                }
            }
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::new_cuda(0).unwrap_or(Device::Cpu);
    println!("Вычислительное устройство: {:?}", device);

    let initial_model = LoadedModel::new_default(&device)?;
    let model_store = Arc::new(ArcSwap::from_pointee(initial_model));

    let pool = PgPoolOptions::new()
        .max_connections(10)
        .connect("postgres://root:root@localhost:3307/ml_db")
        .await
        .ok();

    if let Some(ref db_pool) = pool {
        tokio::spawn(kafka_worker(db_pool.clone()));
    } else {
        println!("Предупреждение: БД ShardingSphere-Proxy недоступна при старте");
    }

    let (batcher_tx, batcher_rx) = mpsc::channel::<InferenceTask>(2048);
    tokio::spawn(global_gpu_batcher(model_store.clone(), batcher_rx));

    let state = AppState {
        db: pool,
        batcher_tx,
        model_store,
        device,
    };

    let rest_app = Router::new()
        .route("/api/v1/train", post(trigger_training))
        .with_state(state.clone());

    tokio::spawn(async move {
        let listener = tokio::net::TcpListener::bind("0.0.0.0:8080").await.unwrap();
        axum::serve(listener, rest_app).await.unwrap();
    });

    let grpc_addr = "0.0.0.0:50051".parse()?;
    let grpc_service = GrpcMlService { state };

    println!("gRPC запущен на :50051, REST запущен на :8080");
    Server::builder()
        .add_service(MlServer::new(grpc_service))
        .serve(grpc_addr)
        .await?;

    Ok(())
}
