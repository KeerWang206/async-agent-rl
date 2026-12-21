"""vLLM worker extension. RPC payloads contain just a local snapshot path."""


class WebShopWorker:
    def webshop_load_actor(self, path):
        import torch
        from safetensors.torch import load_file

        model = self.get_model()
        state = load_file(path)
        with torch.no_grad():
            loaded = model.load_weights(state.items())
        missing = {k for k, _ in model.named_parameters()} - loaded
        if missing:
            raise RuntimeError(f"vLLM missed parameters: {sorted(missing)[:10]}")
        torch.cuda.synchronize()
        return len(loaded)

    def webshop_actor_digest(self):
        """Offline benchmark only. Hash every worker parameter outside the timer."""
        import hashlib

        import torch

        digest = hashlib.sha256()
        for name, param in sorted(self.get_model().named_parameters()):
            digest.update(name.encode())
            digest.update(param.detach().cpu().contiguous().view(torch.uint8).numpy())
        return digest.hexdigest()
