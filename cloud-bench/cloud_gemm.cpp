#include "rxn.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include <dlfcn.h>
#include <string>
using namespace rxn;
using Clock=std::chrono::steady_clock;
using I=int64_t;
using dg=void(*)(int,int,int,I,I,I,double,const double*,I,const double*,I,double,double*,I);
using sg=void(*)(int,int,int,I,I,I,float,const float*,I,const float*,I,float,float*,I);
using ndg=void(*)(int,int,int,int,int,int,double,const double*,int,const double*,int,double,double*,int);
int main(int argc,char**argv){
if(argc!=3) return 1;
void* ob=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);void* net=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL);if(!ob||!net){fprintf(stderr,"%s\n",dlerror());return 2;}
auto D=(dg)dlsym(ob,"scipy_cblas_dgemm64_");auto S=(sg)dlsym(ob,"scipy_cblas_sgemm64_");auto N=(ndg)dlsym(net,"cblas_dgemm");auto set=(void(*)(int))dlsym(ob,"scipy_openblas_set_num_threads64_");auto get=(int(*)())dlsym(ob,"scipy_openblas_get_num_threads64_");auto conf=(const char*(*)())dlsym(ob,"scipy_openblas_get_config64_");auto core=(const char*(*)())dlsym(ob,"scipy_openblas_get_corename64_");if(!D||!S||!N||!set||!get||!conf||!core)return 3;fprintf(stderr,"%s; core %s\n",conf(),core());
puts("threads,m,k,n,round,method,median_ms,ref_max_abs,reference_max_abs,cancel_first");
for(int th:{1,4}){set(th);if(get()!=th)return 4;Executor ex({size_t(th),64,256u<<20,true});Workspace ws(2u<<20);
for(int n:{128,512,1024}){
size_t count=size_t(n)*n;std::vector<float>a(count),b(count),out(count),ref(count);std::vector<double>x(count),y(count),z(count);uint32_t state=9413;
for(auto* v:{&a,&b})for(auto &f:*v){state=1664525u*state+1013904223u;f=(int(state>>8)-8388608)*0x1p-23f;}
TensorView A{a.data(),DType::F32,2,{n,n},{n,1}},B{b.data(),DType::F32,2,{n,n},{n,1}},C{out.data(),DType::F32,2,{n,n},{n,1}};
auto run=[&](int method){if(method==0){if(ex.gemm_f32(A,B,C,1,0,false,false,ws)!=Status::Ok)std::exit(5);}else if(method==2){S(101,111,111,n,n,n,1,a.data(),n,b.data(),n,0,out.data(),n);}else{if(method!=3){std::copy(a.begin(),a.end(),x.begin());std::copy(b.begin(),b.end(),y.begin());}if(method==4)N(101,111,111,n,n,n,1,x.data(),n,y.data(),n,0,z.data(),n);else D(101,111,111,n,n,n,1,x.data(),n,y.data(),n,0,z.data(),n);if(method!=3)std::copy(z.begin(),z.end(),out.begin());}};
const char*names[]={"rxn_strict_f32","openblas_dgemm_full","openblas_sgemm","openblas_dgemm_pure","netlib_dgemm_full"};int methods=th==1?5:4;
run(0);ref=out;std::copy(a.begin(),a.end(),x.begin());std::copy(b.begin(),b.end(),y.begin());for(int i=0;i<methods;i++)run(i);
for(int round=0;round<5;round++)for(int pos=0;pos<methods;pos++){int method=(round+pos)%methods;std::vector<double>times;double err=0,ind=0;for(int rep=0;rep<3;rep++){auto t=Clock::now();run(method);times.push_back(std::chrono::duration<double,std::milli>(Clock::now()-t).count());if(method==3)std::copy(z.begin(),z.end(),out.begin());for(size_t i=0;i<count;i++)err=std::max(err,std::abs(double(ref[i])-out[i]));for(int i=0;i<16;i++){int r=(i*31)%n,c=(i*53)%n;long double sum=0;for(int j=0;j<n;j++)sum+=(long double)a[r*n+j]*b[j*n+c];ind=std::max(ind,std::abs(double(float(sum))-out[r*n+c]));}}std::sort(times.begin(),times.end());if(method==0&&(err!=0||ind!=0))return 6;printf("%d,%d,%d,%d,%d,%s,%.6f,%.9g,%.9g,\n",th,n,n,n,round+1,names[method],times[1],err,ind);fflush(stdout);}
std::fill(a.begin(),a.end(),0);std::fill(b.begin(),b.end(),1);for(int i=0;i<n;i++){a[i*n]=0x1p60f;a[i*n+n-2]=-0x1p60f;a[i*n+n-1]=1;}for(int method=0;method<methods;method++){if(method==3)continue;run(method);printf("%d,%d,%d,%d,0,%s,,,,%g\n",th,n,n,n,names[method],out[0]);} }
}
}
