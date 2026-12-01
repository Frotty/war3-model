import shader from './shaders/webgpu/mips.wgsl?raw';

interface MipResources {
    sampler: GPUSampler;
    shaderModule: GPUShaderModule;
    buffer: GPUBuffer;
    pipelines: Map<GPUTextureFormat, GPURenderPipeline>;
}

const resourcesByDevice = new WeakMap<GPUDevice, MipResources>();

export function generateMips(device: GPUDevice, texture: GPUTexture): void {
    if (texture.mipLevelCount <= 1) return;
    let resources = resourcesByDevice.get(device);
    if (!resources) {
        const buffer = device.createBuffer({
            label: 'mips vertex buffer',
            size: 4 * 2 * 6,
            usage: GPUBufferUsage.VERTEX,
            mappedAtCreation: true
        });
        new Float32Array(
            buffer.getMappedRange(0, buffer.size)
        ).set([
            0, 0,
            1, 0,
            0, 1,
            0, 1,
            1, 0,
            1, 1
        ]);
        buffer.unmap();

        const shaderModule = device.createShaderModule({
            label: 'mips shader module',
            code: shader
        });

        const sampler = device.createSampler({
            label: 'mips sampler',
            minFilter: 'linear'
        });
        resources = {buffer, shaderModule, sampler, pipelines: new Map()};
        resourcesByDevice.set(device, resources);
    }

    const {buffer, shaderModule, sampler, pipelines} = resources;
    let pipeline = pipelines.get(texture.format);
    if (!pipeline) {
        pipeline = device.createRenderPipeline({
            label: 'mips pipeline',
            layout: 'auto',
            vertex: {
                module: shaderModule,
                buffers: [{
                    arrayStride: 8,
                    attributes: [{
                        shaderLocation: 0,
                        offset: 0,
                        format: 'float32x2' as const
                    }]
                }]
            },
            fragment: {
                module: shaderModule,
                targets: [{ format: texture.format }]
            }
        });
        pipelines.set(texture.format, pipeline);
    }

    const encoder = device.createCommandEncoder({
        label: 'mips encoder'
    });

    for (let i = 1; i < texture.mipLevelCount; ++i) {
        for (let j = 0; j < texture.depthOrArrayLayers; ++j) {
            const bindGroup = device.createBindGroup({
                layout: pipeline.getBindGroupLayout(0),
                entries: [
                    {
                        binding: 0,
                        resource: sampler
                    },
                    {
                        binding: 1,
                        resource: texture.createView({
                            dimension: '2d',
                            baseMipLevel: i - 1,
                            mipLevelCount: 1,
                            baseArrayLayer: j,
                            arrayLayerCount: 1
                        })
                    }
                ]
            });

            const renderPassDescriptor = {
                label: 'mips render pass',
                colorAttachments: [
                    {
                        view: texture.createView({
                            dimension: '2d',
                            baseMipLevel: i,
                            mipLevelCount: 1,
                            baseArrayLayer: j,
                            arrayLayerCount: 1
                        }),
                        loadOp: 'clear',
                        storeOp: 'store'
                    },
                ],
            } as const;

            const pass = encoder.beginRenderPass(renderPassDescriptor);
            pass.setPipeline(pipeline);
            pass.setVertexBuffer(0, buffer);
            pass.setBindGroup(0, bindGroup);
            pass.draw(6);
            pass.end();
        }
    }
    const commandBuffer = encoder.finish();
    device.queue.submit([commandBuffer]);
}
