package com.example.mlplugin;

import org.apache.shardingsphere.sharding.api.sharding.standard.PreciseShardingValue;
import org.apache.shardingsphere.sharding.api.sharding.standard.RangeShardingValue;
import org.apache.shardingsphere.sharding.api.sharding.standard.StandardShardingAlgorithm;

import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Properties;

public final class MlShardingAlgorithm implements StandardShardingAlgorithm<Comparable<?>> {

    private Properties props;

    @Override
    public void init(final Properties props) {
        this.props = props;
    }

    @Override
    public String doSharding(final Collection<String> availableTargetNames,
                             final PreciseShardingValue<Comparable<?>> shardingValue) {
        List<String> targets = new ArrayList<>(availableTargetNames);
        int shardCount = targets.size();
        Comparable<?> value = shardingValue.getValue();

        int targetIndex;
        if (value instanceof Number) {
            targetIndex = RustNativeBridge.routeNumeric(((Number) value).longValue(), shardCount);
        } else {
            targetIndex = RustNativeBridge.routeByMl(String.valueOf(value), shardCount);
        }

        return targets.get(Math.max(0, Math.min(targetIndex, shardCount - 1)));
    }

    @Override
    public Collection<String> doSharding(final Collection<String> availableTargetNames,
                                         final RangeShardingValue<Comparable<?>> shardingValue) {
        return availableTargetNames;
    }

    @Override
    public String getType() {
        return "RUST_ML_ROUTER";
    }
}
