package com.example.mlplugin;

public final class RustNativeBridge {

    static {
        System.loadLibrary("sharding_jni");
    }

    private RustNativeBridge() {
    }

    public static native int routeByMl(String shardingValue, int shardCount);

    public static native int routeNumeric(long tenantId, int shardCount);
}
