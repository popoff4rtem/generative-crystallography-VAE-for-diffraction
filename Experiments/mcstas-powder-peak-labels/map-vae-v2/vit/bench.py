"""Check real forward/backward throughput before choosing a CUDA configuration."""
import time
import torch
from spatial import ViTVAEForLatentMaps

def main():
    print(torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,flush=True)
    for width,depth,heads,batch in [(128,2,2,32),(128,3,2,32),(192,3,3,32),(96,2,3,32),(128,2,2,64)]:
        try:
            model=ViTVAEForLatentMaps((512,512),(16,16),1,width,depth,heads,2.,4,0.).cuda()
            opt=torch.optim.AdamW(model.parameters(),foreach=True)
            x=torch.rand(batch,1,512,512,device='cuda')
            torch.cuda.reset_peak_memory_stats()
            for step in range(13):
                if step==3:
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    rec,mu,lv=model(x)
                assert rec.shape==x.shape and mu.shape==lv.shape==(batch,4,32,32)
                loss=(x-rec.float()).square().mean()+.001*(mu.float().square()+lv.float().exp()-lv.float()-1).mean()
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            elapsed=(time.perf_counter()-start)/10
            print(width,depth,heads,batch,'ms',round(1000*elapsed,2),'seconds per epoch',round(elapsed*15955/batch,2),
                  'peak MB',round(torch.cuda.max_memory_allocated()/1e6),'loss',float(loss),flush=True)
        except RuntimeError as err:
            print(str(err)[:300],flush=True)

if __name__=='__main__':main()
