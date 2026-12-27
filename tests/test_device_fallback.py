import sys,types,unittest
from unittest import mock
import glacier.model as m

def fake_torch(cuda,mps):
    calls=[]
    t=types.ModuleType("torch")
    t.cuda=types.SimpleNamespace(is_available=lambda:cuda,synchronize=lambda:calls.append("cuda.sync"),empty_cache=lambda:calls.append("cuda.empty"),memory_allocated=lambda:1,memory_reserved=lambda:2)
    t.mps=types.SimpleNamespace(synchronize=lambda:calls.append("mps.sync"),empty_cache=lambda:calls.append("mps.empty"))
    t.backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda:mps))
    return t,calls

class DeviceFallback(unittest.TestCase):
    def run_with(self,cuda,mps):
        t,calls=fake_torch(cuda,mps)
        with mock.patch.dict(sys.modules,{"torch":t}):
            device=m.pick_device();old=m.DEVICE;m.DEVICE=device
            try:memory=m.release_idle_memory("test")
            finally:m.DEVICE=old
        return device,memory,calls
    def test_cuda_is_preferred(self):
        device,memory,calls=self.run_with(True,True)
        self.assertEqual(device,"cuda");self.assertEqual(memory,{"allocated":1,"reserved":2});self.assertIn("cuda.empty",calls)
    def test_apple_gpu_without_cuda(self):
        device,memory,calls=self.run_with(False,True)
        self.assertEqual(device,"mps");self.assertEqual(memory,{"allocated":None,"reserved":None})
        self.assertFalse([c for c in calls if c.startswith("cuda")])
    def test_cpu_without_any_gpu(self):
        device,memory,calls=self.run_with(False,False)
        self.assertEqual(device,"cpu");self.assertEqual(calls,[])

if __name__=="__main__":unittest.main()
