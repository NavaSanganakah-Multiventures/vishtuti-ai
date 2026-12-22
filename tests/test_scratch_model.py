"""Tiny real-PyTorch architecture regressions (skip if PyTorch unavailable)."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
try:
    import torch
    from torch.nn import functional as F
except (ImportError,OSError):
    torch=None
if torch is not None:
    sys.path.insert(0,str(ROOT/"tools"))
    try:
        import scratch_model as sm
        import train_scratch as runner
    finally:
        sys.path.pop(0)


@unittest.skipIf(torch is None,"Optional PyTorch fixture requires CPU Torch")
class ScratchModelTests(unittest.TestCase):
    def setUp(self):
        self.config,_=runner.load_profile(ROOT/"configs/scratch_profiles.json","smoke")
        torch.manual_seed(42)

    def test_dilation_one_matches_full_causal_short_reference(self):
        q=torch.randn(2,4,7,8)
        k,v=torch.randn(2,2,7,8),torch.randn(2,2,7,8)
        out=sm.bounded_dilated_attention(q,k,v,dilation=1,window=16,query_block=3,phase_group=2)
        expected=F.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),is_causal=True)
        self.assertTrue(torch.allclose(out,expected,atol=1e-6,rtol=1e-5))

    def test_dilation_two_nondivisible_length_matches_sparse_reference(self):
        q,k,v=torch.randn(2,4,7,8),torch.randn(2,2,7,8),torch.randn(2,2,7,8)
        delta=torch.arange(7)[:,None]-torch.arange(7)[None,:]
        mask=(delta>=0)&(delta%2==0)&(delta//2<3)
        expected=F.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),attn_mask=mask)
        out=sm.bounded_dilated_attention(q,k,v,dilation=2,window=3,query_block=2,phase_group=2)
        self.assertTrue(torch.allclose(out,expected,atol=1e-6,rtol=1e-5))

    def test_attention_masks_are_bounded(self):
        q,k,v=torch.randn(1,4,37,8),torch.randn(1,2,37,8),torch.randn(1,2,37,8)
        real=F.scaled_dot_product_attention
        shapes=[]
        def observed(*args,**kwargs):
            shapes.append(kwargs["attn_mask"].shape)
            return real(*args,**kwargs)
        with patch.object(sm.F,"scaled_dot_product_attention",side_effect=observed):
            sm.bounded_dilated_attention(q,k,v,dilation=2,window=5,query_block=3,phase_group=2)
        self.assertTrue(shapes)
        self.assertTrue(all(rows<=3 and cols<=7 for rows,cols in shapes))

    def test_future_tokens_do_not_influence_past_logits(self):
        model=sm.ScratchLM(self.config).eval()
        first=torch.tensor([[2,11,21,31,41,51,0]])
        second=torch.tensor([[2,11,21,31,99,98,97]])
        with torch.no_grad():
            a,b=model(first),model(second)
        self.assertTrue(torch.allclose(a[:,:4],b[:,:4],atol=1e-6,rtol=1e-5))

    def test_chunk_loss_and_checkpointed_backward(self):
        model=sm.ScratchLM(self.config).eval()
        ids=torch.tensor([[2,7,8,9,10,11,0]])
        with torch.no_grad():
            expected=F.cross_entropy(model(ids[:,:-1]).reshape(-1,self.config["vocab_size"]),ids[:,1:].reshape(-1))
            actual=model.next_token_loss(ids,block_tokens=2)
        self.assertTrue(torch.allclose(expected,actual,atol=1e-6,rtol=1e-5))
        model.train()
        model.next_token_loss(ids,block_tokens=2).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(model.embedding.weight.grad.abs().sum().item(),0)
        self.assertEqual(sum(p.numel() for p in model.parameters()),runner.parameter_count(self.config))

    def test_adafactor_small_initial_step_is_finite_when_available(self):
        if not hasattr(torch.optim,"Adafactor"):
            self.skipTest("torch.optim.Adafactor unavailable")
        model=sm.ScratchLM(self.config).train()
        optimizer=runner.build_optimizer("adafactor",model,torch,1e-4)
        ids=torch.tensor([[2,7,8,9,10,11,0]])
        before=model.embedding.weight.detach().clone()
        loss=model.next_token_loss(ids,block_tokens=2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step()
        self.assertTrue(torch.isfinite(model.embedding.weight).all().item())
        self.assertFalse(torch.equal(before,model.embedding.weight))

    def test_pytorch_adafactor_requested_lr_changes_update(self):
        if not hasattr(torch.optim,"Adafactor"):
            self.skipTest("torch.optim.Adafactor unavailable")
        # Actual PyTorch API uses lr as a maximum relative-step cap;
        # Transformers' relative_step argument does not apply here.
        updates=[]
        for lr in (1e-4,1e-3):
            layer=torch.nn.Linear(2,2,bias=False)
            with torch.no_grad():
                layer.weight.fill_(1.0)
            before=layer.weight.detach().clone()
            layer.weight.grad=torch.ones_like(layer.weight)
            optimizer=runner.build_optimizer("adafactor",layer,torch,lr)
            self.assertEqual(optimizer.param_groups[0]["lr"],lr)
            optimizer.step()
            updates.append((before-layer.weight.detach()).abs().sum().item())
        self.assertGreater(updates[0],0)
        self.assertGreater(updates[1],updates[0]*2)

    def test_rope_rejects_position_limit(self):
        with self.assertRaisesRegex(ValueError,"position limit"):
            sm.apply_rope(torch.randn(1,1,5,8),1e6,4)


if __name__=="__main__":
    unittest.main()
