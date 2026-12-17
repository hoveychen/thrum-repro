// Bind the atlas of a scan to a different UV topology by local normal rays.
// Each ray is bidirectional. Only outward-facing source triangles qualify.
// Source triangles are indexed once and shared by all the worker threads.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <thread>
#include <vector>

namespace {
struct V {
    float x,y,z;
    float operator[](int a) const { return a==0 ? x : a==1 ? y : z; }
    V operator+(V v) const {return {x+v.x,y+v.y,z+v.z};}
    V operator-(V v) const {return {x-v.x,y-v.y,z-v.z};}
    V operator*(float f) const {return {x*f,y*f,z*f};}
};
float dot(V a,V b){ return a.x*b.x+a.y*b.y+a.z*b.z; }
V cross(V a,V b){ return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
struct Tri {V a,e1,e2,n,c; int id;};
struct Bounds {
    float lo[3]={1e10f,1e10f,1e10f};
    float hi[3]={-1e10f,-1e10f,-1e10f};
    int left=-1,right=-1,begin=0,end=0;
    void add(V p){
        for(int i=0;i<3;i++){lo[i]=std::min(lo[i],p[i]);hi[i]=std::max(hi[i],p[i]);}
    }
    int axis() const {
        int a=0;
        for(int i=1;i<3;i++)if(hi[i]-lo[i]>hi[a]-lo[a])a=i;
        return a;
    }
    bool intersects(V p,V inv,float radius) const {
        float l=-radius,h=radius;
        for(int i=0;i<3;i++){
            float a=(lo[i]-p[i])*inv[i],b=(hi[i]-p[i])*inv[i];
            l=std::max(l,std::min(a,b));h=std::min(h,std::max(a,b));
        }
        return l<=h;
    }
};
float inv(float a){return std::abs(a)>1e-10f?1.f/a:std::copysign(1e10f,a);}
struct Surface {
    std::vector<Tri> tris;
    std::vector<Bounds> tree;
    int index(int start,int end){
        Bounds box;
        for(int i=start;i<end;i++){
            const Tri& t=tris[i];
            box.add(t.a);box.add(t.a+t.e1);box.add(t.a+t.e2);
        }
        int id=(int)tree.size();
        tree.push_back(box);
        if(end-start<=7){
            tree[id].begin=start;
            tree[id].end=end;
        }else{
            int a=box.axis(),mid=(start+end)/2;
            std::nth_element(tris.begin()+start,tris.begin()+mid,tris.begin()+end,
                [a](const Tri& a0,const Tri& a1){return a0.c[a]<a1.c[a];});
            int l=index(start,mid),r=index(mid,end);
            tree[id].left=l;tree[id].right=r;
        }
        return id;
    }
    Surface(int n,const V* v,const int* f){
        tris.reserve(n);
        tree.reserve(n);
        for(int i=0;i<n;i++){
            V a=v[f[i*3]],b=v[f[i*3+1]],c=v[f[i*3+2]];
            V e1=b-a,e2=c-a,N=cross(e1,e2);
            float area=std::sqrt(dot(N,N));
            if(area>1e-12f)tris.push_back({a,e1,e2,N*(1.f/area),(a+b+c)*(1.f/3),i});
        }
        index(0,(int)tris.size());
    }
    void query(V p,V dir,float radius,int& hit,float* uv) const {
        V invD{inv(dir.x),inv(dir.y),inv(dir.z)};
        int stack[64]={0},count=1;
        float best=radius;
        hit=-1;
        while(count){
            const auto& node=tree[stack[--count]];
            if(!node.intersects(p,invD,best))continue;
            if(node.left>=0){
                stack[count++]=node.left;stack[count++]=node.right;
                continue;
            }
            for(int i=node.begin;i<node.end;i++){
                const auto& t=tris[i];
                float cosine=dot(t.n,dir);
                if(cosine<.045f)continue;
                V q=cross(dir,t.e2),o=p-t.a;
                float iv=1.f/dot(q,t.e1);
                float u=dot(o,q)*iv;
                if(u<-.00001f || u>1.00001f)continue;
                V h=cross(o,t.e1);
                float v=dot(h,dir)*iv;
                if(v<-.00001f || u+v>1.00001f)continue;
                float dist=dot(h,t.e2)*iv;
                float score=std::abs(dist)+.021f*(1.f-cosine);
                if(score>=best)continue;
                best=score;hit=t.id;uv[0]=u;uv[1]=v;uv[2]=dist;uv[3]=cosine;
            }
        }
    }
};
}
extern "C" void* prepare(int n,const V* v,const int* f){return new Surface(n,v,f);}
extern "C" void release(void* scene){delete static_cast<Surface*>(scene);}
extern "C" void cast(const void* ptr,int count,const V* pts,const V* dirs,float range,int* hit,float* result){
    auto scene=static_cast<const Surface*>(ptr);
    auto run=[&](int a,int b){
        for(int j=a;j<b;j++)scene->query(pts[j],dirs[j],range,hit[j],result+4*j);
    };
    int workers=std::min(6,std::max(1,count/8192));
    std::vector<std::thread> pool;
    for(int k=1;k<workers;k++)pool.emplace_back(run,count*k/workers,count*(k+1)/workers);
    run(0,count/workers);
    for(auto& thread:pool)thread.join();
}
