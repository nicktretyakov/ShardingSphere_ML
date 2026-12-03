# Распределённая ML-платформа на Rust + Apache ShardingSphere

Полный шаблон высоконагруженной распределённой ML-платформы с балансировкой запросов через ShardingSphere-Proxy, гибридным API (gRPC + REST), глобальным GPU-батчингом на Candle, горячей перезагрузкой весов через `ArcSwap` и Java/Rust JNI-плагином для умного роутинга SQL-запросов.

## Структура проекта

- `docker-compose.yml` — инфраструктура (ShardingSphere-Proxy, PostgreSQL x2, Kafka, Zookeeper).
- `config/shardingsphere/` — конфигурация прокси и правил шардирования.
- `ml-core/` — основной ML-сервис на Rust (Tonic gRPC с `StreamPredict`, Axum REST, Kafka консьюмер, глобальный батчер GPU, `ArcSwap` для моделей).
- `sharding-jni-plugin/rust-jni/` — нативная библиотека на Rust (`cdylib`) для вызова из JVM.
- `sharding-jni-plugin/java-spi/` — Java SPI-плагин для Apache ShardingSphere (`StandardShardingAlgorithm`).

## Быстрый старт

1. Запустите инфраструктуру:
   ```bash
   docker-compose up -d
   ```
2. Соберите и запустите `ml-core`:
   ```bash
   cd ml-core
   cargo run --release
   ```
3. Сборка JNI-плагина (опционально для кастомного роутинга в Proxy):
   ```bash
   cd sharding-jni-plugin/rust-jni && cargo build --release
   cd ../java-spi && mvn clean package
   ```
