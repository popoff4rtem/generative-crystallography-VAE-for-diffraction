// Elastic, unpolarized McStas 3.5.1 PowderN specialization: solid cylinder, no texture,
// no intrinsic width or focusing, default branch probabilities. Beam and detector use metres.
#ifdef CPU_CHECK
#include <cmath>
#include <cstdint>
#define DEV inline
#else
#define DEV __device__ __forceinline__
#endif
#define PI_CONST 3.14159265358979323846
struct Vec { double x,y,z; };
DEV Vec add(Vec a, Vec b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
DEV Vec scale(Vec a,double k){return {a.x*k,a.y*k,a.z*k};}
DEV double dot(Vec a,Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
DEV Vec cross(Vec a,Vec b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
DEV Vec normalized(Vec a){return scale(a,1./sqrt(dot(a,a)));}
DEV unsigned long long mix64(unsigned long long v){
    v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;
    v=(v^(v>>27))*0x94d049bb133111ebULL;
    return v^(v>>31);
}
DEV double uniform(unsigned long long &state){
    state+=0x9e3779b97f4a7c15ULL;
    return (double)(mix64(state)>>11)*1.1102230246251565e-16;
}
DEV bool radial(Vec p,Vec u,double radius,double &lo,double &hi){
    double a=u.x*u.x+u.z*u.z;
    double b=p.x*u.x+p.z*u.z;
    double c=p.x*p.x+p.z*p.z-radius*radius;
    if(a<1e-28){lo=-1.e28;hi=1.e28;return c<=0;}
    double disc=b*b-a*c;
    if(disc<0)return false;
    double root=sqrt(disc);
    lo=(-b-root)/a;hi=(-b+root)/a;
    return true;
}
DEV bool cylinder(Vec p,Vec u,double &lo,double &hi){
    if(!radial(p,u,.05,lo,hi))return false;
    if(fabs(u.y)>1e-14){
        double t1=(-.05-p.y)/u.y,t2=(.05-p.y)/u.y;
        lo=fmax(lo,fmin(t1,t2));hi=fmin(hi,fmax(t1,t2));
    }else if(fabs(p.y)>.05)return false;
    lo=fmax(0.,lo);return hi>lo;
}
DEV void count_weight(double *target, double value){
#ifdef CPU_CHECK
    *target+=value;
#else
    atomicAdd(target,value);
#endif
}
DEV void trace_one(int index,const double *rays,unsigned long long seed,const double *qv,
                   const double *line_strength,const double *prefix,const double *magfrac,
                   int lines,double absorb_v,double inc,double *out){
    const double *r=rays+7*(index/16);
    Vec pos={r[0],r[1],r[2]}, velocity={r[3],r[4],r[5]};
    double speed=sqrt(dot(velocity,velocity)), inv=1./speed,weight=r[6]/16.,mf=0;
    Vec u=scale(velocity,inv);
    unsigned long long state=mix64(seed)^mix64((unsigned long long)index);
    double lo,hi;
    if(cylinder(pos,u,lo,hi)){
        int low=0,high=lines;
        while(low<high){int mid=(low+high)/2;if(qv[mid]<=2*speed)low=mid+1;else high=mid;}
        int allowed=low;
        double attenuation=absorb_v*inv+inc+(allowed?prefix[allowed-1]*inv*inv:0.);
        double full=hi-lo,branch=uniform(state);
        if(branch<.1){
            pos=add(pos,scale(u,hi));
            weight*=exp(-attenuation*full)/.1;
        }else{
            double path=uniform(state)*full;
            pos=add(pos,scale(u,lo+path));
            double az=2*PI_CONST*uniform(state);
            if(branch<.2){
                double cy=2*uniform(state)-1,sy=sqrt(fmax(0.,1-cy*cy));
                u={sy*cos(az),cy,sy*sin(az)};
                weight*=full*inc/.1;
            }else{
                if(!allowed)return;
                int line=(int)(uniform(state)*allowed);
                double s=.5*qv[line]*inv,c=1-2*s*s,st=2*s*sqrt(fmax(0.,1-s*s));
                Vec basis=normalized(cross(u,fabs(u.x)<.8?Vec{1,0,0}:Vec{0,0,1}));
                Vec other=cross(u,basis);
                u=add(scale(u,c),add(scale(basis,st*cos(az)),scale(other,st*sin(az))));
                weight*=allowed*full*line_strength[line]*inv*inv/.8;mf=magfrac[line];
            }
            if(!cylinder(pos,u,lo,hi))return;
            weight*=exp(-attenuation*(path+hi));
        }
    }
    // The banana accepts the outgoing SIDE of a cylinder of radius .5 and half-height .25.
    if(!radial(pos,u,.5,lo,hi)||hi<=0)return;
    Vec hit=add(pos,scale(u,hi));
    if(fabs(hit.y)>.25)return;
    double phi=atan2(hit.x,hit.z)*180/PI_CONST,wave=2*PI_CONST/(.00158825361*speed);
    if(phi< -170||phi>=170||wave<.1||wave>=10)return;
    int i=(int)((phi+170)*(512./340)),j=(int)((wave-.1)*(512./9.9));
    int pixel=j*512+i, size=512*512;
    count_weight(out+pixel,weight);
    count_weight(out+size+pixel,weight*weight);
    count_weight(out+2*size+pixel,1.);
    if(mf>0){double partial=weight*mf;count_weight(out+3*size+pixel,partial);count_weight(out+4*size+pixel,partial*partial);}
}
#ifdef CPU_CHECK
extern "C" void scatter(int nr,const double *r,unsigned long long seed,const double *q,const double *s,
                         const double *pref,const double *mf,int nl,double a,double inc,double *out){
    for(int k=0;k<nr*16;k++)trace_one(k,r,seed,q,s,pref,mf,nl,a,inc,out);
}
#else
extern "C" __global__ void scatter(int nr,const double *r,unsigned long long seed,const double *q,const double *s,
                                   const double *pref,const double *mf,int nl,double a,double inc,double *out){
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index<nr*16)trace_one(index,r,seed,q,s,pref,mf,nl,a,inc,out);
}
#endif
