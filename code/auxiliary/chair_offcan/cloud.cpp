// CPU orthographic point renderer. No surface reconstruction, shadows or postprocessing.
// The view-space z-buffer contains just the spherical footprint of each supplied point.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {
using V = std::array<double,3>;
constexpr int K=16;

struct Tree {
    const std::vector<V> &x;
    std::vector<int> ids;
    explicit Tree(const std::vector<V> &x) : x(x), ids(x.size()) {
        std::iota(ids.begin(),ids.end(),0);
        split(0,int(x.size()),0);
    }
    void split(int a,int b,int d) {
        if(b-a<2)return;
        int m=(a+b)/2;
        std::nth_element(ids.begin()+a,ids.begin()+m,ids.begin()+b,[&](int j,int k){
            return x[j][d]<x[k][d]||(x[j][d]==x[k][d]&&j<k);
        });
        split(a,m,(d+1)%3);
        split(m+1,b,(d+1)%3);
    }
    struct Knn {
        double r[K]; int id[K];
        Knn() {std::fill(r,r+K,std::numeric_limits<double>::infinity());}
        void add(double v,int idx) {
            if(v>=r[K-1])return;
            int i=K-1;
            while(i>0&&v<r[i-1]){r[i]=r[i-1];id[i]=id[i-1];i--;}
            r[i]=v;id[i]=idx;
        }
    };
    void query(const V& p,int a,int b,int d,Knn &nb) const {
        if(a>=b)return;
        int m=(a+b)/2,j=ids[m],e=(d+1)%3;
        const V &q=x[j];
        double dx=q[0]-p[0],dy=q[1]-p[1],dz=q[2]-p[2],diff=p[d]-q[d];
        nb.add(dx*dx+dy*dy+dz*dz,j);
        if(diff<=0){
            query(p,a,m,e,nb);
            if(diff*diff<=nb.r[K-1])query(p,m+1,b,e,nb);
        }else{
            query(p,m+1,b,e,nb);
            if(diff*diff<=nb.r[K-1])query(p,a,m,e,nb);
        }
    }
    V normal(const V& p) const {
        Knn nb; query(p,0,int(ids.size()),0,nb);
        V mean{};
        for(int k:nb.id)for(int d=0;d<3;d++)mean[d]+=x[k][d]/K;
        double cov[3][3]={},v[3][3]={{1,0,0},{0,1,0},{0,0,1}};
        for(int k:nb.id){
            V m={x[k][0]-mean[0],x[k][1]-mean[1],x[k][2]-mean[2]};
            for(int i=0;i<3;i++)for(int j=0;j<3;j++)cov[i][j]+=m[i]*m[j];
        }
        // Jacobi diagonalization of the local covariance. PCA only sets shading.
        for(int step=0;step<13;step++){
            int a=0,b=1;
            if(std::abs(cov[0][2])>std::abs(cov[a][b])){a=0;b=2;}
            if(std::abs(cov[1][2])>std::abs(cov[a][b])){a=1;b=2;}
            if(std::abs(cov[a][b])<1e-10)break;
            double t=.5*std::atan2(2*cov[a][b],cov[b][b]-cov[a][a]);
            double c=std::cos(t),s=std::sin(t);
            auto rot=[&](double& l, double& r){double a=c*l-s*r;r=s*l+c*r;l=a;};
            for(int i=0;i<3;i++)rot(cov[i][a],cov[i][b]);
            for(int i=0;i<3;i++)rot(cov[a][i],cov[b][i]);
            for(int i=0;i<3;i++)rot(v[i][a],v[i][b]);
        }
        int i=0;
        for(int j=1;j<3;j++)if(cov[j][j]<cov[i][i])i=j;
        double sign=v[2][i]<0?-1:1;
        return {v[0][i]*sign,v[1][i]*sign,v[2][i]*sign};
    }
};
}

extern "C" int cloud_render(const double *data,int count,int width,int height,double rad,unsigned char *pixels) {
    if(count<K || rad<=0)return 1;
    std::vector<V> x(count);
    for(int i=0;i<count;i++)for(int j=0;j<3;j++)x[i][j]=data[3*i+j];
    Tree tree(x);
    std::vector<float> zbuffer(width*height,-std::numeric_limits<float>::infinity());
    const double radius2=rad*rad;
    for(int i=0; i<count; i++){
        const V& p=x[i]; V n=tree.normal(p);
        if(p[0]-rad<0||p[1]-rad<0||p[0]+rad>=width||p[1]+rad>=height)return 2;
        const double l=std::max(0.,-.37*n[0]-.52*n[1]+.77*n[2]);
        const double shade=.10+.47*l+.12*n[2]+.34*p[2]/width;
        const int x0=int(std::ceil(p[0]-rad)),x1=int(std::floor(p[0]+rad));
        const int y0=int(std::ceil(p[1]-rad)),y1=int(std::floor(p[1]+rad));
        for(int y=y0;y<=y1;y++){
            double dy=y-p[1],r2=radius2-dy*dy;
            for(int x=x0,k=y*width+x0;x<=x1;x++,k++){
                double dx=x-p[0];
                if(dx*dx>r2)continue;
                double dz=std::sqrt(r2-dx*dx);
                const float z=float(p[2]+dz);
                if(z<=zbuffer[k])continue;
                zbuffer[k]=z;
                const double s=std::clamp(shade+(.21*dz-.085*dx-.128*dy)/rad,0.,1.);
                pixels[3*k+0]=static_cast<uint8_t>(std::round(39+s*143));
                pixels[3*k+1]=static_cast<uint8_t>(std::round(96+s*128));
                pixels[3*k+2]=static_cast<uint8_t>(std::round(142+s*107));
            }
        }
    }
    return 0;
}
