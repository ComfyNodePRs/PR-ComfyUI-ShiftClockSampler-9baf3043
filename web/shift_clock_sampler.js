import { app } from "../../scripts/app.js";

const NODE_NAME = "ShiftClockSampler";
const DUAL_CLOCK_SAMPLERS = ["euler", "res_multistep"];

function widget(node, name) {
    return node.widgets?.find((candidate) => candidate.name === name);
}

function updateSamplerOptions(node) {
    const mode = widget(node, "sampling_mode");
    const sampler = widget(node, "integrator");
    if (!mode || !sampler) {
        return;
    }

    const values = mode.value === "comfy_native"
        ? node.shiftClockNativeSamplers
        : DUAL_CLOCK_SAMPLERS;
    sampler.options = { ...sampler.options, values: [...values] };
    if (!values.includes(sampler.value)) {
        sampler.value = values[0];
    }
    node.setDirtyCanvas(true, true);
}

function installSamplerModeWidget(node) {
    const mode = widget(node, "sampling_mode");
    const sampler = widget(node, "integrator");
    if (!mode || !sampler || node.shiftClockNativeSamplers) {
        return;
    }

    node.shiftClockNativeSamplers = [...sampler.options.values];
    const callback = mode.callback;
    mode.callback = function (value, ...args) {
        mode.value = value;
        callback?.call(this, value, ...args);
        updateSamplerOptions(node);
    };
    updateSamplerOptions(node);
}

app.registerExtension({
    name: "ShiftClockSampler.dynamicSamplerList",

    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_NAME) {
            return;
        }

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = onNodeCreated?.apply(this, args);
            installSamplerModeWidget(this);
            return result;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (...args) {
            const result = onConfigure?.apply(this, args);
            installSamplerModeWidget(this);
            updateSamplerOptions(this);
            return result;
        };
    },
});
