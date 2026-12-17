// Two-sided, finite segments for the groom. Use the same triangle index and
// acceleration structure as the normal-map projector. Distances are in mm.
#include "projector.cpp"

namespace {
int firstContact(const Surface& scene, V a, V b, float skip, float& fraction) {
    V d=b-a, mid=(a+b)*.5f, invD{inv(d.x),inv(d.y),inv(d.z)};
    float length=std::sqrt(dot(d,d));
    int hit=-1,stack[64]={0},count=1;
    fraction=1.000001f;
    if(length<=std::max(skip,1e-7f))return hit;
    float start=skip/length;
    while(count){
        const auto& node=scene.tree[stack[--count]];
        if(!node.intersects(mid,invD,.500002f))continue;
        if(node.left>=0){
            stack[count++]=node.left;stack[count++]=node.right;
            continue;
        }
        for(int i=node.begin;i<node.end;i++){
            const auto& tri=scene.tris[i];
            V q=cross(d,tri.e2),o=a-tri.a;
            float det=dot(tri.e1,q);
            if(std::abs(det)<1e-10f)continue;
            float u=dot(o,q)/det;
            if(u<-.000001f||u>1.000001f)continue;
            V h=cross(o,tri.e1);
            float v=dot(h,d)/det;
            if(v<-.000001f||u+v>1.000001f)continue;
            float t=dot(h,tri.e2)/det;
            if(t<=start||t>=fraction)continue;
            hit=tri.id;
            fraction=t;
        }
    }
    return hit;
}

bool pierces(V start,V end,V a,V e1,V e2) {
    V dir=end-start, q=cross(dir,e2),o=start-a;
    float det=dot(e1,q);
    if(std::abs(det)<1e-10f)return false;
    float u=dot(o,q)/det;
    if(u<0 || u>1)return false;
    V h=cross(o,e1);
    float v=dot(h,dir)/det;
    if(v<0 || u+v>1)return false;
    float t=dot(h,e2)/det;
    return t>=0 && t<=1;
}

// A Catmull-Rom span can dip through the skin and turn back out between
// two adjacent samples. Bound the *whole* cubic with its Bezier hull, then
// find plane crossings on monotone intervals. Keep the two intersections
// of a shallow dip distinct even when the endpoints are on the same side.
struct Cubic {
    V a,b,c,d; // Bezier controls, in the same mm coordinates as the Face
    Bounds box;
    Cubic(V prev,V p,V q,V next):
        a(p),b(p+(q-prev)*(1.f/6.f)),c(q-(next-p)*(1.f/6.f)),d(q) {
        box.add(a);box.add(b);box.add(c);box.add(d);
    }

    bool intersects(const Tri& tri, double skip, double& best) const {
        auto distance=[&](V v){
            return (double(v.x)-tri.a.x)*tri.n.x+(double(v.y)-tri.a.y)*tri.n.y+
                   (double(v.z)-tri.a.z)*tri.n.z;
        };
        double p=distance(a), q=distance(b), r=distance(c), s=distance(d);
        if((p>=0&&q>=0&&r>=0&&s>=0)||(p<=0&&q<=0&&r<=0&&s<=0)){
            // Coplanar contact is not a crossing. Preserve a non-root knot
            // landing exactly in the plane at the end of the span.
            if(s!=0||(p==0&&q==0&&r==0))return false;
        }
        double A=s-3*r+3*q-p, B=r-2*q+p, C=q-p;
        auto height=[&](double u){return u==1?s:((A*u+3*B)*u+3*C)*u+p;};
        double cuts[4]={0};
        int n=1;
        auto insert=[&](double t){if(t>0&&t<1)cuts[n++]=t;};
        double disc=B*B-A*C;
        if(disc>0){
            double root=-B-std::copysign(std::sqrt(disc),B);
            if(A!=0)insert(root/A);
            if(root!=0)insert(C/root);
            if(n==3&&cuts[2]<cuts[1])std::swap(cuts[1],cuts[2]);
        }
        cuts[n++]=1.;
        for(int i=1;i<n;i++){
            double lo=cuts[i-1],hi=cuts[i],fl=height(lo),fh=height(hi);
            if(lo>=best||fl==0||(fh!=0&&std::signbit(fl)==std::signbit(fh)))continue;
            if(fh!=0){
                for(int k=0;k<34;k++){
                    double mid=(lo+hi)*.5, fm=height(mid);
                    if(fm==0){hi=mid;break;}
                    if(std::signbit(fm)==std::signbit(fl))lo=mid;
                    else hi=mid;
                }
            }
            if(hi>=best)continue;
            // Project onto the triangle's best-conditioned coordinate plane.
            double t=hi, u=1-t, delta[3], travel=0;
            int axis=0;
            for(int j=0;j<3;j++){
                double v=u*u*u*a[j]+3*u*u*t*b[j]+3*u*t*t*c[j]+t*t*t*d[j];
                delta[j]=v-tri.a[j];travel+=(v-a[j])*(v-a[j]);
                if(std::abs(tri.n[j])>std::abs(tri.n[axis]))axis=j;
            }
            if(travel<=skip*skip)continue;
            int x=(axis+1)%3, y=(axis+2)%3;
            double det=double(tri.e1[x])*tri.e2[y]-double(tri.e1[y])*tri.e2[x];
            if(!det)continue;
            double h=(delta[x]*tri.e2[y]-delta[y]*tri.e2[x])/det;
            double k=(tri.e1[x]*delta[y]-tri.e1[y]*delta[x])/det;
            if(h>=-1.e-6&&k>=-1.e-6&&h+k<=1.000001){
                best=t;
                return true;
            }
        }
        return false;
    }

    int contact(const Surface& scene, double skip, float& t) const {
        double best=2.;
        int id=-1,stack[64]={0},count=1;
        while(count){
            const auto& node=scene.tree[stack[--count]];
            if(box.lo[0]>node.hi[0]||box.hi[0]<node.lo[0]||
               box.lo[1]>node.hi[1]||box.hi[1]<node.lo[1]||
               box.lo[2]>node.hi[2]||box.hi[2]<node.lo[2])continue;
            if(node.left>=0){
                stack[count++]=node.left;stack[count++]=node.right;
            }else{
                for(int i=node.begin;i<node.end;i++)
                    if(intersects(scene.tris[i],skip,best))id=scene.tris[i].id;
            }
        }
        t=float(best);
        return id;
    }
};

// A moving span is bounded by the two cubics P(t) +/- E(t) * wind.
// The wind line meets a triangle when it projects inside all three edges
// and its two extreme points straddle the plane. These five conditions
// are scalar cubics in t. A negative Bezier hull rejects an entire interval.
struct Conditions {
    double v[5][4];
    bool possible(int depth=0) const {
        bool full=true;
        for(const auto& row:v){
            double upper=std::max(std::max(row[0],row[1]),std::max(row[2],row[3]));
            if(upper<0.)return false;
            if(row[0]<0.||row[1]<0.||row[2]<0.||row[3]<0.)full=false;
        }
        if(full||depth==20)return true; // Keep unresolved, very narrow intervals conservative.
        Conditions left,right;
        for(int i=0;i<5;i++){
            const auto& row=v[i];
            double ab=(row[0]+row[1])*.5,bc=(row[1]+row[2])*.5,cd=(row[2]+row[3])*.5;
            left.v[i][0]=row[0];left.v[i][1]=ab;left.v[i][2]=.5*(ab+bc);
            right.v[i][3]=row[3];right.v[i][2]=cd;right.v[i][1]=.5*(bc+cd);
            left.v[i][3]=right.v[i][0]=.5*(left.v[i][2]+right.v[i][1]);
        }
        return left.possible(depth+1)||right.possible(depth+1);
    }

    void skipStart(double t){
        // de Casteljau split at the end of the intentional root contact.
        for(auto& row:v)
            for(int j=3;j>0;j--)
                for(int i=0;i<j;i++)
                    row[i]+=t*(row[i+1]-row[i]);
    }
};

float splineScale(const Surface& scene,const Cubic& span,V wind,
                  float prev,float p,float q,float next,bool root) {
    if(std::max(std::max(prev,p),std::max(q,next))<=0.f)return 1.f;
    const V points[4]={span.a,span.b,span.c,span.d};
    // Absolute Catmull-Rom weights. Negative lobes mean the preceding
    // and following controls can move an otherwise stationary span.
    const float extent[4]={p,p+(prev+q)/6.f,q+(p+next)/6.f,q};
    Bounds box;
    for(int j=0;j<4;j++){
        box.add(points[j]+wind*extent[j]);box.add(points[j]-wind*extent[j]);
    }
    double start=0.;
    if(root){
        float speed=0;
        for(int j=0;j<3;j++){
            V d=points[j+1]-points[j];
            speed=std::max(speed,3*(std::sqrt(dot(d,d))+
                          std::sqrt(dot(wind,wind))*std::abs(extent[j+1]-extent[j])));
        }
        start=std::min(1.,.01/std::max(double(speed),1.e-9));
    }
    float limit=1.f;
    int stack[64]={0},count=1;
    while(count){
        const auto& node=scene.tree[stack[--count]];
        if(box.lo[0]>node.hi[0]||box.hi[0]<node.lo[0]||
           box.lo[1]>node.hi[1]||box.hi[1]<node.lo[1]||
           box.lo[2]>node.hi[2]||box.hi[2]<node.lo[2])continue;
        if(node.left>=0){
            stack[count++]=node.left;stack[count++]=node.right;
            continue;
        }
        for(int i=node.begin;i<node.end;i++){
            const auto& tri=scene.tris[i];
            float direction=dot(tri.n,wind);
            V axis=direction<0?wind*(-1):wind;
            V side1=cross(axis,tri.e1),side2=cross(axis,tri.e2-tri.e1),side3=cross(tri.e2,axis);
            Conditions tests{};
            double heights[4],travel[4];
            bool near=false,far=false;
            for(int j=0;j<4;j++){
                V delta=points[j]-tri.a;
                heights[j]=dot(tri.n,delta);travel[j]=std::abs(direction)*extent[j];
                near|=heights[j]<=limit*travel[j];
                far|=heights[j]>=-limit*travel[j];
                tests.v[2][j]=dot(side1,delta);
                tests.v[3][j]=dot(side2,delta-tri.e1);
                tests.v[4][j]=dot(side3,delta);
            }
            if(!near||!far)continue;
            auto touchesPlane=[&](float magnitude){
                Conditions trial=tests;
                for(int j=0;j<4;j++){
                    trial.v[0][j]=magnitude*travel[j]+heights[j];
                    trial.v[1][j]=magnitude*travel[j]-heights[j];
                }
                if(root)trial.skipStart(start);
                return trial.possible();
            };
            if(!touchesPlane(limit))continue;
            float lo=0,hi=limit;
            for(int it=0;it<10;it++){
                float mid=(lo+hi)*.5f;
                if(touchesPlane(mid))hi=mid;else lo=mid;
            }
            limit=lo*.92f;
            if(limit==0)return 0;
        }
    }
    return limit;
}

bool overlaps(const Tri& t,V a,V b,V c) {
    if(pierces(a,b,t.a,t.e1,t.e2) || pierces(b,c,t.a,t.e1,t.e2)
        || pierces(c,a,t.a,t.e1,t.e2))return true;
    V x=t.a, y=x+t.e1, z=x+t.e2;
    return pierces(x,y,a,b-a,c-a) || pierces(y,z,a,b-a,c-a)
        || pierces(z,x,a,b-a,c-a);
}

bool touches(const Surface& scene,V a,V b,V c,V d,bool quad) {
    Bounds box;
    box.add(a);box.add(b);box.add(c);if(quad)box.add(d);
    int stack[64]={0},count=1;
    while(count){
        const auto& node=scene.tree[stack[--count]];
        if(box.lo[0]>node.hi[0] || box.hi[0]<node.lo[0] ||
           box.lo[1]>node.hi[1] || box.hi[1]<node.lo[1] ||
           box.lo[2]>node.hi[2] || box.hi[2]<node.lo[2])continue;
        if(node.left>=0){
            stack[count++]=node.left;stack[count++]=node.right;
            continue;
        }
        for(int i=node.begin;i<node.end;i++){
            const auto& t=scene.tris[i];
            if(overlaps(t,a,b,c) || (quad && overlaps(t,c,d,a)))return true;
        }
    }
    return false;
}

// All three wind bases displace along the same axis. The complete region
// swept by a strand segment is a planar trapezoid, even when its endpoints
// have unrelated phases. Shortening either end preserves containment.
float safeScale(const Surface& scene,V a,V b,V da,V db) {
    if(dot(da,da)+dot(db,db)<1.e-12f)return 1.f;
    auto collision=[&](float f){
        return touches(scene,a-da*f,b-db*f,b+db*f,a+da*f,true);
    };
    if(!collision(1.f))return 1.f;
    float lo=0.,hi=1.;
    for(int i=0;i<8;i++){
        float mid=(lo+hi)*.5f;
        if(collision(mid))hi=mid;else lo=mid;
    }
    return lo*.91f;
}
}

extern "C" void hair_hits(const void* ptr,int count,const V* a,const V* b,
                          float skip,int* hits,float* fraction) {
    const auto& scene=*static_cast<const Surface*>(ptr);
    auto run=[&](int start,int end){
        for(int i=start;i<end;i++)
            hits[i]=firstContact(scene,a[i],b[i],skip,fraction[i]);
    };
    int workers=std::min(8,1+count/10000);
    std::vector<std::thread> pool;
    for(int i=1;i<workers;i++)
        pool.emplace_back(run,count*i/workers,count*(i+1)/workers);
    run(0,count/workers);
    for(auto& thread:pool)thread.join();
}

// Audit the viewer's instanced strand geometry using its decoded control
// records. Fusing posing and intersection avoids copying the whole groom
// per frame. wave stores the three coefficients of the drive uniform.
extern "C" void hair_pose(const void* ptr,int count,int size,const V* points,
                          const unsigned short* links,const int* faces,const V* offset,
                          const V* wave,const V* wind,const V* drive,int* hits,V* origins) {
    const auto& scene=*static_cast<const Surface*>(ptr);
    auto run=[&](int start,int end){
        for(int i=start;i<end;i++){
            int hit=-1;
            V prev{};
            for(int j=0;j<size;j++){
                int k=i*size+j;
                const auto* pin=links+4*k;
                V q=points[k];
                int sum=pin[1]+pin[2]+pin[3];
                if(sum){
                    const auto* idx=faces+3*pin[0];
                    float scale=1.f/(sum>=65534?sum:65535);
                    q=q+offset[idx[0]]*(pin[1]*scale)+offset[idx[1]]*(pin[2]*scale)
                       +offset[idx[2]]*(pin[3]*scale);
                }
                q=q+(*wind)*dot(wave[k],*drive);
                if(j==0)origins[i]=q;
                else{
                    float t;
                    hit=firstContact(scene,prev,q,j==1?.01f:0.f,t);
                    if(hit>=0)break;
                }
                prev=q;
            }
            hits[i]=hit;
        }
    };
    int workers=std::min(8,1+count*size/12000);
    std::vector<std::thread> pool;
    for(int i=1;i<workers;i++)
        pool.emplace_back(run,count*i/workers,count*(i+1)/workers);
    run(0,count/workers);
    for(auto& thread:pool)thread.join();
}

extern "C" void hair_curves(const void* ptr,int count,int size,const V* data,
                            float skip,int* hits,float* time) {
    const auto& scene=*static_cast<const Surface*>(ptr);
    auto run=[&](int start,int end){
        for(int i=start;i<end;i++){
            const V* p=data+i*size;
            for(int j=0;j+1<size;j++){
                V prev=j?p[j-1]:p[0]*2-p[1];
                V next=j+2<size?p[j+2]:p[j+1]*2-p[j];
                int k=i*(size-1)+j;
                hits[k]=Cubic(prev,p[j],p[j+1],next).contact(scene,j?0:skip,time[k]);
            }
        }
    };
    int workers=std::min(8,1+count*size/12000);
    std::vector<std::thread> pool;
    for(int i=1;i<workers;i++)
        pool.emplace_back(run,count*i/workers,count*(i+1)/workers);
    run(0,count/workers);
    for(auto& thread:pool)thread.join();
}

extern "C" void hair_curve_motion(const void* ptr,int count,int size,const V* data,
                                  const float* extent,const V* wind,float* safe) {
    const auto& scene=*static_cast<const Surface*>(ptr);
    auto run=[&](int start,int end){
        for(int i=start;i<end;i++){
            const V* p=data+i*size;
            const float* e=extent+i*size;
            for(int j=0;j+1<size;j++){
                V prev=j?p[j-1]:p[0]*2-p[1];
                V next=j+2<size?p[j+2]:p[j+1]*2-p[j];
                float left=j?e[j-1]:2*e[0]+e[1];
                float right=j+2<size?e[j+2]:2*e[j+1]+e[j];
                safe[i*(size-1)+j]=splineScale(scene,Cubic(prev,p[j],p[j+1],next),
                                                *wind,left,e[j],e[j+1],right,j==0);
            }
        }
    };
    int workers=std::min(8,1+count*size/12000);
    std::vector<std::thread> pool;
    for(int i=1;i<workers;i++)
        pool.emplace_back(run,count*i/workers,count*(i+1)/workers);
    run(0,count/workers);
    for(auto& thread:pool)thread.join();
}

extern "C" void hair_sweep(const void* ptr,int count,const V* a,const V* b,
                           const V* da,const V* db,float* safe) {
    const auto& scene=*static_cast<const Surface*>(ptr);
    auto run=[&](int start,int end){
        for(int i=start;i<end;i++)
            safe[i]=db?safeScale(scene,a[i],b[i],da[i],db[i]):
                  (touches(scene,a[i],b[i],da[i],a[i],false)?0.f:1.f);
    };
    int workers=std::min(8,1+count/4000);
    std::vector<std::thread> pool;
    for(int i=1;i<workers;i++)
        pool.emplace_back(run,count*i/workers,count*(i+1)/workers);
    run(0,count/workers);
    for(auto& thread:pool)thread.join();
}
