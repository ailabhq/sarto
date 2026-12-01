# ComfyUI-GGUF Qwen3-VL text encoder GGUF vs Qwen-Image-2.1 (ComfyUI a2103ae, ComfyUI-GGUF 6ea2651)

The Qwen3-VL-8B-Instruct Q4_K_M text-encoder GGUF through ComfyUI-GGUF's loader produces the legacy 3-layer, 12288-wide
embeddings. Qwen-Image-2.1's transformer expects 4096-wide (context_in_dim 4096), so the first sampler node fails:

  0%|          | 0/8 [00:00<?, ?it/s]
  0%|          | 0/8 [00:00<?, ?it/s]
[1m[31m[ERROR][0m !!! Exception during processing !!! Given normalized_shape=[4096], expected input with shape [*4096], but got input of size[1, 512, 12288]
[1m[31m[ERROR][0m Traceback (most recent call last):
  File "$IMG_ROOT/comfyui/execution.py", line 568, in execute
    output_data, output_ui, has_subgraph, has_pending_tasks = await get_output_data(prompt_id, unique_id, obj, input_data_all, execution_block_cb=execution_block_cb, pre_execute_cb=pre_execute_cb, v3_data=v3_data)
                                                              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The run had zero images. Comfy's own off-the-shelf quantized text encoder for 2.1, qwen3vl_8b_w4a8.safetensors (includes the
vision tower), works for both text-to-image and editing, so that is what qwen-comfy-q8 uses instead. The moved files
(qwen-comfy-q8.{json,samples.json,log}) are the failed run with the GGUF text encoder.
