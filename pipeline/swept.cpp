// Conservative contact test between disjoint triangles on a linearly
// interpolated surface. Units are model millimetres. A fixed axis which
// separates with the same ordering at both ends separates throughout.
// If the separating axis changes, subdivide time. A tolerance-sized
// unresolved interval is reported, never assumed clear.
#include <algorithm>
#include <cmath>

namespace {
inline double low(double x,double y){return x<y?x:y;}
inline double high(double x,double y){return x>y?x:y;}
struct V {
    double x,y,z;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator*(double k) const {return {x*k,y*k,z*k};}
    double dot(V b) const {return x*b.x+y*b.y+z*b.z;}
    V cross(V b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
struct Edges {V v[3];};
struct Tri {
    V a,b,c;
    Tri mid(const Tri &t) const {return {(a+t.a)*.5,(b+t.b)*.5,(c+t.c)*.5};}
    Edges edges() const {return {b-a,c-b,a-c};}
};
inline double mn(double x,double y,double z){return low(x,low(y,z));}
inline double mx(double x,double y,double z){return high(x,high(y,z));}

struct Span {
    Tri a,b;
    // Signed gap between projected intervals. A nonzero value certifies
    // disjointness and its sign records which triangle comes first.
    int order(V n,double clearance) const {
        const double a0=a.a.dot(n), a1=a.b.dot(n), a2=a.c.dot(n);
        const double b0=b.a.dot(n), b1=b.b.dot(n), b2=b.c.dot(n);
        if(mx(a0,a1,a2)+clearance<mn(b0,b1,b2))return 1;
        if(mx(b0,b1,b2)+clearance<mn(a0,a1,a2))return -1;
        return 0;
    }
};
bool contact(const Span &lo,const Span &hi,int depth,double margin) {
    const Span m{lo.a.mid(hi.a),lo.b.mid(hi.b)};
    const auto aa=m.a.edges(), bb=m.b.edges();
    const auto &a=aa.v,&b=bb.v;
    const V na=a[0].cross(a[1]),nb=b[0].cross(b[1]);
    bool clear=false;
    const auto separated=[&](V n){
        const double square=n.dot(n);
        if(square<1e-26)return false;
        const double gap=margin ? margin*std::sqrt(square) : 0.;
        int s=lo.order(n,gap);
        if(s && s==hi.order(n,gap))return true;
        if(!clear && m.order(n,gap))clear=true;
        return false;
    };
    if(separated(na)||separated(nb))return false;
    for(const V &i:a)for(const V &j:b)if(separated(i.cross(j)))return false;
    // In-plane axes also handle two coplanar faces.
    for(const V &i:a)if(separated(na.cross(i)))return false;
    for(const V &j:b)if(separated(nb.cross(j)))return false;
    if(!clear || depth==0)return true;
    return contact(lo,m,depth-1,margin)||contact(m,hi,depth-1,margin);
}
struct Box {
    V lo,hi;
    int index;
};
V point(const double *v,int i){v+=i*3;return {v[0],v[1],v[2]};}
Tri load(const double *v,const int *t){return {point(v,t[0]),point(v,t[1]),point(v,t[2])};}
}

// Each interval has two endpoints, indexed in a shared frame table.
// A nonzero partition limits testing to faces on opposite sides of its
// index. Each output row marks the triangles involved in a contact.
extern "C" void swept_clearance(int vertices,int faces,int count,int split,double margin,const double *frames,
                      const int *segments,const int *indices,unsigned char *out) {
    Box *boxes=new Box[faces];
    int *next=split ? new int[faces] : nullptr;
    for(int i=0;i<faces;i++)boxes[i].index=i;
    for(int k=0;k<count;k++){
        const double *l=frames+3LL*vertices*segments[2*k];
        const double *r=frames+3LL*vertices*segments[2*k+1];
        auto row=out+static_cast<long long>(k)*faces;
        for(int i=0;i<faces;i++){
            int id=boxes[i].index;
            const int *t=indices+3*id;
            V a=point(l,t[0]),b=a;
            for(int end=0;end<2;end++)for(int j=0;j<3;j++){
                const auto v=end?r:l;
                const auto p=point(v,t[j]);
                a={low(p.x,a.x),low(p.y,a.y),low(p.z,a.z)};
                b={high(p.x,b.x),high(p.y,b.y),high(p.z,b.z)};
            }
            // Pad just the high end. Either order of the two triangles
            // now requires the same positive separation along an axis.
            boxes[i]={a,b+V{margin,margin,margin},id};
        }
        // The first large triangle soup has no spatial order. Only
        // adjacent intervals benefit from the preceding insertion order.
        if(faces>128 && (!k || segments[2*k]!=segments[2*k-1])){
            std::sort(boxes,boxes+faces,[](const Box &a,const Box &b){return a.lo.x<b.lo.x;});
        }else for(int i=1;i<faces;i++){
            Box item=boxes[i];
            int j=i;
            while(j>0 && boxes[j-1].lo.x>item.lo.x){boxes[j]=boxes[j-1];--j;}
            boxes[j]=item;
        }
        // On a partitioned sweep most triangles can belong to the
        // stationary surroundings. Skip runs in the same partition.
        if(split){
            int after[2]={faces,faces};
            for(int i=faces-1;i>=0;--i){
                int group=boxes[i].index<split;
                next[i]=after[1-group];
                after[group]=i;
            }
        }
        for(int i=0;i<faces;i++){
            const Box &a=boxes[i];
            const int *u=indices+3*a.index;
            for(int j=split?next[i]:i+1;j<faces && boxes[j].lo.x<=a.hi.x;){
                const Box &b=boxes[j];
                ++j;
                if(split && j<faces && (a.index<split)==(boxes[j].index<split))j=next[j];
                if(a.lo.y>b.hi.y||b.lo.y>a.hi.y||a.lo.z>b.hi.z||b.lo.z>a.hi.z)continue;
                const int *v=indices+3*b.index;
                bool adjacent=false;
                for(int h=0;h<3;h++)adjacent|=(u[h]==v[0]||u[h]==v[1]||u[h]==v[2]);
                if(adjacent)continue;
                if(contact({load(l,u),load(l,v)},{load(r,u),load(r,v)},20,margin))
                    row[a.index]=row[b.index]=1;
            }
        }
    }
    delete[] next;
    delete[] boxes;
}

// Many moving filaments against one surface. Build a partition tree for
// the surface only, refit its bounds at every interval and use the exact
// same narrow phase as swept_clearance. The original sweep remains the
// default, including all of the oral validation gates.
#include <vector>
#include <thread>
namespace {
Box envelope(const Box &a,const Box &b) {
    return {{low(a.lo.x,b.lo.x),low(a.lo.y,b.lo.y),low(a.lo.z,b.lo.z)},
            {high(a.hi.x,b.hi.x),high(a.hi.y,b.hi.y),high(a.hi.z,b.hi.z)},-1};
}
Box extent(const double *l,const double *r,const int *t) {
    V a=point(l,*t);
    Box b={a,a,-1};
    for(auto p:{l,r}) for(int i=0;i<3;i++) {
        V v=point(p,t[i]);
        b=envelope(b,{v,v,-1});
    }
    return b;
}
struct Partition {
    const int *indices;
    std::vector<Box> boxes;
    std::vector<int> order;
    // Preorder. Store the first index outside this subtree in each
    // internal node, and the original triangle id in every leaf.
    explicit Partition(int n,const int *t):indices(t),order(n){
        boxes.reserve(2*n);
        for(int i=0;i<n;i++)order[i]=i;
    }
    void build(const double *frame,int start,int end){
        int root=(int)boxes.size();
        if(end-start==1){
            boxes.push_back({{},{},order[start]});
            return;
        }
        boxes.push_back({});
        Box bounds=extent(frame,frame,indices+3*order[start]);
        for(int i=start+1;i<end;i++)
            bounds=envelope(bounds,extent(frame,frame,indices+3*order[i]));
        V d=bounds.hi-bounds.lo;
        int j=d.x>=d.y && d.x>=d.z ? 0 : d.y>=d.z ? 1 : 2;
        auto cen=[&](int i){
            const int *t=indices+3*i;
            return frame[3LL*t[0]+j]+frame[3LL*t[1]+j]+frame[3LL*t[2]+j];
        };
        int mid=(start+end)/2;
        std::nth_element(order.begin()+start,order.begin()+mid,order.begin()+end,
                         [&](int a,int b){return cen(a)<cen(b);});
        build(frame,start,mid);
        build(frame,mid,end);
        boxes[root].index=-(int)boxes.size();
    }
    void refit(const double *l,const double *r){
        for(int j=(int)boxes.size()-1;j>=0;j--){
            int id=boxes[j].index;
            if(id<0){
                int left=j+1, k=boxes[left].index;
                boxes[j]=envelope(boxes[left],boxes[k<0?-k:left+1]);
            } else boxes[j]=extent(l,r,indices+3*id);
            boxes[j].index=id;
        }
    }
    static bool disjoint(const Box &a,const Box &b){
        return a.lo.y>b.hi.y||b.lo.y>a.hi.y||a.lo.z>b.hi.z||b.lo.z>a.hi.z||
               a.lo.x>b.hi.x||b.lo.x>a.hi.x;
    }
    // The six consecutive triangles of a ribbon have a common small
    // swept envelope. One traversal also works for arbitrary partitions
    // and the short final group. Retain the individual bounds and tests.
    static constexpr int block=6;
    void query(const double *l,const double *r,int first,int end,double margin,unsigned char *row)const{
        Box bounds[block],whole{};
        V h{margin,margin,margin};
        for(int id=first;id<end;id++){
            Box a=extent(l,r,indices+3*id);
            a.lo=a.lo-h;
            a.hi=a.hi+h;
            bounds[id-first]=a;
            whole=id==first?a:envelope(whole,a);
        }
        for(int i=0;i<(int)boxes.size();){
            const Box &b=boxes[i++];
            if(disjoint(whole,b)){
                if(b.index<0)i=-b.index;
                continue;
            }
            if(b.index<0)continue;
            const int *v=indices+3*b.index;
            for(int id=first;id<end;id++){
                if(disjoint(bounds[id-first],b))continue;
                const int *u=indices+3*id;
                bool adjacent=false;
                for(int j=0;j<3;j++)adjacent|=(u[j]==v[0]||u[j]==v[1]||u[j]==v[2]);
                if(adjacent)continue;
                if(contact({load(l,u),load(l,v)},{load(r,u),load(r,v)},20,margin))
                    row[id]=row[b.index]=1;
            }
        }
    }
};
}
extern "C" void swept_partition(int vertices,int faces,int count,int split,double margin,const double *frames,
                      const int *segments,const int *indices,unsigned char *out){
    Partition tree(split,indices);
    tree.build(frames,0,split);
    // Intervals are independent, with disjoint output rows. Each worker
    // refits a private copy of the bounds. Keep small checks serial.
    const int workers=faces-split<6000?1:std::max(1,std::min({count/3,4,
        static_cast<int>(std::thread::hardware_concurrency()/2)}));
    auto visit=[&](int worker,Partition &local){
        for(int k=worker;k<count;k+=workers){
            const double *l=frames+3LL*vertices*segments[2*k];
            const double *r=frames+3LL*vertices*segments[2*k+1];
            local.refit(l,r);
            auto row=out+static_cast<long long>(k)*faces;
            for(int i=split;i<faces;i+=Partition::block)
                local.query(l,r,i,std::min(i+Partition::block,faces),margin,row);
        }
    };
    std::vector<std::thread> pool;
    for(int i=1;i<workers;i++)
        pool.emplace_back([&,i,local=tree]() mutable {visit(i,local);});
    visit(0,tree);
    for(auto &thread:pool)thread.join();
}
