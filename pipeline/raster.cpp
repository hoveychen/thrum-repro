// Bind one projected triangle and barycentric frame to each covered texel.
static inline float min3(float a,float b,float c){return a<b?(a<c?a:c):(b<c?b:c);}
static inline float max3(float a,float b,float c){return -min3(-a,-b,-c);}
static inline int lo(int a,int b){return a<b?a:b;}
static inline int hi(int a,int b){return a>b?a:b;}
extern "C" void project(int w,int h,int n,const float* xyz,const int* tri,float* depth,int* hit,float* bary) {
 for(int i=0;i<n;++i){
  auto a=xyz+3*tri[3*i], b=xyz+3*tri[3*i+1], c=xyz+3*tri[3*i+2];
  float x1=b[0]-a[0],x2=c[0]-a[0],y1=b[1]-a[1],y2=c[1]-a[1];
  float det=x1*y2-x2*y1;
  if(__builtin_fabsf(det)<1e-10f)continue;
  int xl=hi(0,(int)__builtin_ceilf(min3(a[0],b[0],c[0])));
  int xr=lo(w-1,(int)__builtin_floorf(max3(a[0],b[0],c[0])));
  int yt=hi(0,(int)__builtin_ceilf(min3(a[1],b[1],c[1])));
  int yb=lo(h-1,(int)__builtin_floorf(max3(a[1],b[1],c[1])));
  for(int y=yt;y<=yb;y++)for(int x=xl;x<=xr;x++){
   float u=((x-a[0])*y2-(y-a[1])*x2)/det,v=(x1*(y-a[1])-y1*(x-a[0]))/det;
   if(u<-.00001f||v<-.00001f||u+v>1.00001f)continue;
   int k=y*w+x;
   float z=a[2]+u*(b[2]-a[2])+v*(c[2]-a[2]);
   if(z<=depth[k])continue;
   hit[k]=i;depth[k]=z;bary[k*2]=u;bary[k*2+1]=v;
  }
 }
}
