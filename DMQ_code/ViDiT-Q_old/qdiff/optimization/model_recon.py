import torch
import logging
from tqdm import tqdm

from qdiff.models.quant_layer import QuantLayer
from qdiff.models.quant_block import BaseQuantBlock
from qdiff.models.quant_model import QuantModel
from qdiff.optimization.block_recon import block_reconstruction
from qdiff.optimization.layer_recon import layer_reconstruction, clear_opensora_shared_caches


logger = logging.getLogger(__name__)


def _is_opensora_block(full_name, module_, model):
    if getattr(model, "model_type", None) != "opensora":
        return False
    if ".blocks." not in full_name:
        return False
    if not any(isinstance(child, QuantLayer) for child in module_.modules()):
        return False
    return True


def _set_recon_safe_mode(module, enabled: bool):
    for child in module.modules():
        if isinstance(child, QuantLayer):
            child._ptq_recon_safe_mode = bool(enabled)
            for quantizer_name in ["weight_quantizer", "weight_quantizer_0", "act_quantizer", "act_quantizer_0"]:
                quantizer = getattr(child, quantizer_name, None)
                if quantizer is not None:
                    quantizer._ptq_recon_safe_mode = bool(enabled)


def _opensora_block_index(full_name: str):
    parts = full_name.split(".")
    for idx, part in enumerate(parts[:-1]):
        if part == "blocks":
            try:
                return int(parts[idx + 1])
            except ValueError:
                return None
    return None


def _is_top_level_opensora_block(full_name: str):
    parts = str(full_name).split(".")
    return len(parts) >= 3 and parts[-2] == "blocks" and parts[-1].isdigit()


def _get_opensora_tslwc_cfg(config):
    weight_cfg = getattr(config.quant, "weight", None)
    if weight_cfg is None:
        return None
    return getattr(weight_cfg, "tslwc", None)


def _match_module_keywords(module_name: str, target_keywords):
    module_parts = str(module_name).split(".")
    if module_parts and module_parts[-1] in {
        "weight_quantizer",
        "weight_quantizer_0",
        "act_quantizer",
        "act_quantizer_0",
    }:
        module_parts = module_parts[:-1]
    for keyword in target_keywords:
        keyword_parts = str(keyword).split(".")
        if len(keyword_parts) > len(module_parts):
            continue
        if module_parts[-len(keyword_parts):] == keyword_parts:
            return True
    return False


def _opensora_use_layerwise_reconstruction(config):
    # OpenSora reconstruction should always traverse blocks layer-by-layer so
    # that both plain LWC and TSLWC share the same reconstruction granularity.
    return True


def _should_reconstruct_opensora_layer(full_name, module_, config):
    if ".blocks." not in full_name:
        return False
    block_idx = _opensora_block_index(full_name)
    weight_cfg = getattr(config.quant, "weight", None)
    weight_opt_cfg = getattr(weight_cfg, "optimization", None) if weight_cfg is not None else None
    max_blocks = getattr(weight_opt_cfg, "max_blocks", None) if weight_opt_cfg is not None else None
    if max_blocks is not None and block_idx is not None and block_idx >= int(max_blocks):
        return False
    tslwc_cfg = _get_opensora_tslwc_cfg(config)
    target_keywords = tslwc_cfg.get("target_layer_keywords", ["mlp.fc1", "mlp.fc2"]) if tslwc_cfg is not None else ["mlp.fc1", "mlp.fc2"]
    module_name = getattr(module_.weight_quantizer, "module_name", full_name)
    return _match_module_keywords(module_name, target_keywords)

def model_reconstruction(model, module, calib_data, config, param_types, opt_target, prefix=""):
    # INFO: due to that the layer_reconstruct and block_reconstruct need to feed in the **quantized_whole_model**
    # while the model is used for recursively conduct reconstruction
    # names = []
    # modules = []
    # for name, module in model.named_children():
        # names.append(name)
        # modules.append(module)

    is_root = module is model and prefix == ""
    if is_root:
        _set_recon_safe_mode(model, True)
    try:
        fp_layer_list = getattr(model, "fp_layer_list", [])
        opensora_blockwise_only = getattr(model, "model_type", None) == "opensora"
        opensora_layerwise = opensora_blockwise_only and _opensora_use_layerwise_reconstruction(config)
        max_blocks = None
        if opensora_blockwise_only:
            weight_cfg = getattr(config.quant, "weight", None)
            weight_opt_cfg = getattr(weight_cfg, "optimization", None) if weight_cfg is not None else None
            max_blocks = getattr(weight_opt_cfg, "max_blocks", None) if weight_opt_cfg is not None else None
        # INFO: model is always the whole module, iter through the 'module'
        children = list(module.named_children())
        iterator = children
        if is_root:
            iterator = tqdm(children, desc=f"{opt_target}-recon", leave=True)
        for name, module_ in iterator:
            full_name = prefix + name if prefix else name
            # logger.info(f"{name} {isinstance(module, BaseQuantBlock)}")
            torch.cuda.empty_cache()
        # DIRTY: hard coded output_blocks as last module
        # if name == 'output_blocks':
            # logger.info("Finished calibrating input and mid blocks, saving temporary checkpoint...")
            # torch.save(quantized_whole_model.state_dict(), os.path.join(outpath, "ckpt.pth"))
            # return None

        # if name.isdigit() and int(name) >= 9:
        #     logger.info(f"Saving temporary checkpoint at {name}...")
        #     torch.save(quantized_whole_model.state_dict(), os.path.join(outpath, "ckpt.pth"))

            # layer reconstruction
            if isinstance(module_, QuantLayer):
                if opensora_blockwise_only and not opensora_layerwise:
                    logger.info('Ignore %s reconstruction of layer %s for OpenSora block-wise reconstruction', opt_target, full_name)
                    continue
                if opensora_layerwise and not _should_reconstruct_opensora_layer(full_name, module_, config):
                    logger.info('Skip %s reconstruction of layer %s for OpenSora layer-wise reconstruction', opt_target, full_name)
                    continue
                if module_.ignore_reconstruction is True:
                    logger.info('Ignore {} reconstruction of layer {}'.format(opt_target, full_name))
                    continue
                elif module_.weight_quantizer.module_name.split('.')[0] in fp_layer_list:
                    logger.info('Ignore {} reconstruction of layer {}'.format(opt_target, full_name))
                    continue
                # due to differnet input size, skip opt for kv_linear
                elif 'kv_linear' in module_.weight_quantizer.module_name:
                    logger.info('Ignore {} reconstruction of layer {}'.format(opt_target, full_name))
                    continue
                else:
                    logger.info('{} Reconstruction for layer {}'.format(opt_target, full_name))
                    layer_reconstruction(model, module_, calib_data, config, param_types, opt_target)

            # module reconstruction
            elif isinstance(module_, BaseQuantBlock) or _is_opensora_block(full_name, module_, model):
                if opensora_layerwise:
                    logger.info('Enter %s children of block %s for OpenSora layer-wise reconstruction', opt_target, full_name)
                    model_reconstruction(model, module_, calib_data, config, param_types, opt_target, prefix=full_name+'.')
                    if _is_top_level_opensora_block(full_name):
                        clear_opensora_shared_caches()
                    continue
                if opensora_blockwise_only and max_blocks is not None:
                    block_idx = _opensora_block_index(full_name)
                    if block_idx is not None and block_idx >= int(max_blocks):
                        logger.info(
                            'Skip %s reconstruction of block %s because max_blocks=%s',
                            opt_target,
                            full_name,
                            max_blocks,
                        )
                        continue
                if getattr(module_, "ignore_reconstruction", False) is True:
                    logger.info('Ignore {} reconstruction of block {}'.format(opt_target, full_name))
                    continue
                else:
                    logger.info('{} Reconstruction for block {}'.format(opt_target, full_name))
                    block_reconstruction(model, module_, calib_data, config, param_types, opt_target)

            else:
                model_reconstruction(model, module_, calib_data, config, param_types, opt_target, prefix=full_name+'.')
    finally:
        if is_root:
            clear_opensora_shared_caches()
            _set_recon_safe_mode(model, False)



