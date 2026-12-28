import unittest
from unittest.mock import patch
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from recall.recall import calibration_totals, Store, pairs, probe, run_question, shares, C, S, labels

torch.set_num_threads(2)

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)

    def test_restore(self):
        for n in (90, 1100, 2309):
            source = [(torch.randn(1,2,n,8), torch.randn(1,2,n,8)) for _ in range(2)]
            store = Store(source)
            restored, _ = store.restore(range(store.off))
            for orig, got, compact in zip(source, pairs(restored), store.resident):
                for x,y,z in zip(orig, got, compact):
                    self.assertTrue(torch.equal(x,y))
                    self.assertNotEqual(x.data_ptr(),z.data_ptr())
                    self.assertEqual(z.untyped_storage().nbytes(),z.nbytes)
            if store.off:
                sparse, _ = store.restore([3,0])
                positions = [*range(S+C), *range(S+3*C,S+4*C), *range(S+store.off*C,n)]
                torch.testing.assert_close(pairs(sparse)[0][0],source[0][0][:,:,positions])

    def test_shares(self):
        q = torch.randn(2,3,5,8)
        keys = torch.randn(2,13,8)
        old = torch.randn(2,6,1,8).expand(2,6,C,8)
        exact = torch.cat([old.flatten(1,2), keys], dim=1)
        p = torch.einsum("hgmd,hnd->hgmn",q,exact)/8**0.5
        p[..., -5:].masked_fill_(torch.ones(5,5).bool().triu(1),-torch.inf)
        expected = p.softmax(-1)[...,:6*C].unflatten(-1,(6,C)).sum(-1).mean((0,1,2))
        torch.testing.assert_close(shares(q,keys,labels(old)),expected)
        exact, estimate = calibration_totals(q,old,labels(old))
        torch.testing.assert_close(exact,estimate)
        adjusted = shares(q,keys,labels(old),(exact-estimate)[:,None,None,None])
        torch.testing.assert_close(adjusted,expected)
        self.assertTrue(torch.isfinite(shares(q*1000,keys,labels(old))).all())

    @torch.inference_mode()
    def test_gate(self):
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=32,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
            intermediate_size=48)).eval()
        x = torch.randint(0,32,(1,2300))
        store = Store(pairs(model.model(x,use_cache=True).past_key_values))
        q = x[:,:5]
        tok = type("Tok",(),{"all_special_ids": [],"decode":str})
        with patch.object(store,"restore",wraps=store.restore) as restore:
            skipped = run_question(model,tok,store,q,1,2,False)
            self.assertFalse(skipped["triggered"])
            restore.assert_called_once_with([])
        recalled = run_question(model,tok,store,q,0,2,True)
        self.assertTrue(recalled["triggered"])
        self.assertEqual(recalled["never"],skipped["gated"])
        self.assertEqual(recalled["always"],recalled["gated"])
        full, _ = store.restore(range(store.off))
        actual = model(q, past_key_values=full).logits
        torch.testing.assert_close(actual,model(torch.cat((x,q),1)).logits[:,-5:],atol=1e-5,rtol=1e-4)
