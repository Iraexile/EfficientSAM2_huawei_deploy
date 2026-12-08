// Small native planners; all output indices are original post-RoPE bank indices.
#include <vector>
#include <algorithm>
#include <functional>
#include <cmath>
#include <cstdint>
using V=std::vector<int>;
using VV=std::vector<V>;
static int area(const V&a){int x0=16,x1=0,y0=16,y1=0;for(int b:a){x0=std::min(x0,b%16);x1=std::max(x1,b%16);y0=std::min(y0,b/16);y1=std::max(y1,b/16);}return (x1-x0+1)*(y1-y0+1);}
static VV cc(const V&a){
 bool have[256]={};for(int b:a)have[b]=true;VV out;
 for(int b=0;b<256;b++)if(have[b]){V c{b};have[b]=false;for(size_t i=0;i<c.size();i++){int x=c[i];int ns[]={x-16,x+16,x%16?x-1:-1,x%16<15?x+1:-1};for(int n:ns)if(n>=0&&n<256&&have[n]){have[n]=false;c.push_back(n);}}std::sort(c.begin(),c.end());out.push_back(c);}
 return out;
}
extern "C" __declspec(dllexport) int plan(const int* blocks,int mode,int cap,int* ids,int* starts,int* lens){
 V a(blocks,blocks+128);std::sort(a.begin(),a.end());VV g;
 if(mode==0){for(int i=0;i<128;i+=cap)g.emplace_back(a.begin()+i,a.begin()+std::min(i+cap,128));}
 if(mode==1||mode==5){
  auto cs=cc(a);
  std::function<void(V)> split=[&](V c){if((int)c.size()<=cap){g.push_back(c);return;}int x0=16,x1=0,y0=16,y1=0;for(int b:c){x0=std::min(x0,b%16);x1=std::max(x1,b%16);y0=std::min(y0,b/16);y1=std::max(y1,b/16);}bool x=x1-x0>=y1-y0;
   std::sort(c.begin(),c.end(),[&](int u,int v){return x?(u%16*16+u/16)<(v%16*16+v/16):u<v;});
   int n=c.size()/2;split(V(c.begin(),c.begin()+n));split(V(c.begin()+n,c.end()));};
  for(auto c:cs)split(c);
  for(;;){int bi=-1,bj=-1,best=100000,fill=0;
   std::vector<V> box;for(auto &c:g){V z{16,0,16,0};for(int b:c){z[0]=std::min(z[0],b%16);z[1]=std::max(z[1],b%16);z[2]=std::min(z[2],b/16);z[3]=std::max(z[3],b/16);}box.push_back(z);}
   for(int i=0;i<(int)g.size();i++)for(int j=0;j<i;j++)if(g[i].size()+g[j].size()<=(size_t)cap){
    int d,sz=g[i].size()+g[j].size();if(mode==5){auto &a=box[i];auto &b=box[j];d=(std::max(a[1],b[1])-std::min(a[0],b[0])+1)*(std::max(a[3],b[3])-std::min(a[2],b[2])+1)-(a[1]-a[0]+1)*(a[3]-a[2]+1)-(b[1]-b[0]+1)*(b[3]-b[2]+1);}else{V u=g[i];u.insert(u.end(),g[j].begin(),g[j].end());d=area(u)-area(g[i])-area(g[j]);}
    if(d<best||(d==best&&sz>fill)){bi=i;bj=j;best=d;fill=sz;}}
   if(bi<0)break;g[bj].insert(g[bj].end(),g[bi].begin(),g[bi].end());g.erase(g.begin()+bi);}
 }
 if(mode==2){
  // Optimal additive path over ordered blocks within capacity.
  double dp[129];int prev[129];dp[0]=0;
  for(int j=1;j<=128;j++){dp[j]=1e99;for(int i=std::max(0,j-cap);i<j;i++){
   int rows=1;for(int k=i+1;k<j;k++)rows+=a[k]/16!=a[k-1]/16;
   double cost=dp[i]+8+4*rows+0.05*(cap-j+i);
   if(cost<dp[j]){dp[j]=cost;prev[j]=i;}}}
  for(int j=128;j;){int i=prev[j];g.emplace_back(a.begin()+i,a.begin()+j);j=i;}std::reverse(g.begin(),g.end());
 }
 if(mode==3)g=cc(a);
 if(mode==4)g.push_back(a);
 int pos=0,part=0;
 for(auto c:g){
  V tok;for(int b:c)for(int y=0;y<4;y++)for(int x=0;x<4;x++)tok.push_back((b/16*4+y)*64+b%16*4+x);
  std::sort(tok.begin(),tok.end());starts[part]=pos;lens[part++]=tok.size();for(int t:tok)ids[pos++]=t;}
 int step=mode==4?5180:16*cap;
 for(int i=4096;i<9276;i+=step){starts[part]=pos;lens[part++]=std::min(step,9276-i);for(int j=i;j<std::min(i+step,9276);j++)ids[pos++]=j;}
 return part;
}


// Direct bottleneck partitioning on physical-address atoms (no CC extraction).
// Greedy threshold feasibility is exact for this monotone interval service model.
extern "C" __declspec(dllexport) int frontier(const int* blocks,int splits,double alpha,double beta,double overhead,int* ids,int* starts,int* lens){
 V all;for(int i=0;i<128;i++){int b=blocks[i];for(int y=0;y<4;y++)for(int x=0;x<4;x++)all.push_back((b/16*4+y)*64+b%16*4+x);}
 std::sort(all.begin(),all.end());for(int i=4096;i<9276;i++)all.push_back(i);
 int atoms=(all.size()+15)/16;
V transitions(all.size(),0);for(int i=1;i<(int)all.size();i++)transitions[i]=transitions[i-1]+(all[i]/64!=all[i-1]/64);
 auto cost=[&](int a,int b){int windows=1+transitions[std::min(b*16,(int)all.size())-1]-transitions[a*16];
  int n=std::min(b*16,(int)all.size())-a*16;return overhead+alpha*n+beta*windows;};
 auto cuts=[&](double bound,V&ends){ends.clear();int begin=0;
  while(begin<atoms){int end=begin+1; if(cost(begin,end)>bound)return false;
   while(end<atoms&&cost(begin,end+1)<=bound)end++;
   ends.push_back(end);begin=end;if((int)ends.size()>splits)return false;}return true;};
 double lo=0,hi=cost(0,atoms);V ends;
 for(int r=0;r<32;r++){double m=(lo+hi)/2;if(cuts(m,ends))hi=m;else lo=m;}cuts(hi,ends);
 // At most splits; avoid fabricated empty work.
 int begin=0,p=0;for(int end:ends){starts[p]=begin*16;lens[p]=std::min(end*16,(int)all.size())-begin*16;begin=end;p++;}
 std::copy(all.begin(),all.end(),ids);return p;
}
