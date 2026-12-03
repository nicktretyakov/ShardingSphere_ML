use jni::objects::{JClass, JString};
use jni::sys::{jint, jlong};
use jni::JNIEnv;
use std::panic;

#[no_mangle]
pub extern "system" fn Java_com_example_mlplugin_RustNativeBridge_routeByMl(
    mut env: JNIEnv,
    _class: JClass,
    sharding_value: JString,
    shard_count: jint,
) -> jint {
    let result = panic::catch_unwind(panic::AssertUnwindSafe(|| {
        let input: String = match env.get_string(&sharding_value) {
            Ok(s) => s.into(),
            Err(_) => return 0,
        };

        if shard_count <= 0 {
            return 0;
        }

        let anomaly_score = compute_lightweight_ml_score(&input);

        if anomaly_score > 0.85 && shard_count > 1 {
            shard_count - 1
        } else {
            let hash = input.bytes().fold(0u32, |acc, b| acc.wrapping_add(b as u32));
            let regular_shards = (shard_count - 1).max(1) as u32;
            (hash % regular_shards) as jint
        }
    }));

    result.unwrap_or(0)
}

fn compute_lightweight_ml_score(payload: &str) -> f32 {
    if payload.contains("FRAUD") || payload.len() > 256 {
        return 0.95;
    }
    0.12
}

#[no_mangle]
pub extern "system" fn Java_com_example_mlplugin_RustNativeBridge_routeNumeric(
    _env: JNIEnv,
    _class: JClass,
    tenant_id: jlong,
    shard_count: jint,
) -> jint {
    if shard_count <= 0 {
        return 0;
    }
    (tenant_id.abs() % (shard_count as i64)) as jint
}
