"""CPU evaluation of the frozen campaign, retaining pre-transformation outputs."""
from __future__ import annotations
import io
import pickle
from pathlib import Path

import numpy as np
import torch
from ..models.sbi import LIFlowMatchingPosterior


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            return lambda b: torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
        return super().find_class(module,name)


def load_campaign_model(method: str, checkpoint: Path):
    if method == 'cfm':
        blob=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model=LIFlowMatchingPosterior(**blob.get('ctor',{}))
        model.load_state_dict(blob['state_dict'])
        return model.eval()
    with checkpoint.open('rb') as f:model=CPUUnpickler(f).load()
    # Old pickles predate nonpersistent positional buffers; reconstruct only those
    # deterministic buffers. Learned weights and the model architecture are retained.
    for module in model.posterior_estimator.modules():
        name=module.__class__.__name__
        if name=='TransformerEpidemicEmbeddingPerStep':
            if not hasattr(module,'use_latent_self_attention'):module.use_latent_self_attention=False
            if not hasattr(module,'observation_length'):module.observation_length=int(module.d_pos_embedding.num_embeddings)
            if not hasattr(module,'n_dyn'):module.n_dyn=int(module.latent_pos_embedding.num_embeddings)
            if not hasattr(module,'k_m'):module.k_m=module.n_dyn-module.observation_length+1
            for key,value in [('_d_time',torch.arange(module.observation_length)),
                ('_latent_index',torch.arange(module.n_dyn)),('_delay_bias',module._build_delay_bias(-5.0))]:
                if not hasattr(module,key):module.register_buffer(key,value,persistent=False)
        if name=='TransformerEpidemicEmbedding':
            if not hasattr(module,'num_summary_tokens'):module.num_summary_tokens=1
            if not hasattr(module,'use_latent_self_attention'):module.use_latent_self_attention=False
    model.posterior_estimator.to('cpu').eval();model._device=torch.device('cpu')
    return model


@torch.inference_mode()
def draw_campaign_neural(method,model,detections,n_samples=2000,seed=60000):
    torch.manual_seed(seed);D=torch.as_tensor(detections,dtype=torch.float32)
    if method=='cfm':
        raw=[];original=model._unstandardize
        def capture(z):
            theta=original(z);raw.append(theta.detach().cpu().numpy().copy());return theta
        model._unstandardize=capture
        try:L,I=model.sample(D,n_samples,n_steps=100,max_batch=128)
        finally:model._unstandardize=original
        theta=np.concatenate(raw);L=L.cpu().numpy();I=I.cpu().numpy()
        np.testing.assert_array_equal(theta[...,0],L)
        raw_logI=theta[...,1]
    else:
        theta=model.sample((n_samples,),x=D,show_progress_bars=False).detach().cpu().numpy()
        n=len(detections)+27;L=theta[:,:n];raw_logI=theta[:,n:2*n]
        I=np.expm1(raw_logI).clip(min=0)
    if not all(np.isfinite(x).all() for x in (L,I,raw_logI)):
        raise ValueError('nonfinite posterior outputs; do not silently discard draws')
    return {'L':L,'I':I,'raw_log1p_I':raw_logI}
