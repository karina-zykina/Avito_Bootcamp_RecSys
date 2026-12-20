#pragma once
#include "common.h"
struct Stats {
    int id,loc;
    Time first=LLONG_MAX,last=LLONG_MIN;
    int users[3]{}, seen[3]{}, recent[3]{}, today[3]{};
    bool init[3]{};
    float pop=0;
    int head=-1,rank=0;
    void add(const Event& e,Time T){
        int k=e.k;
        first=min(first,e.t);
        if(e.t>=last){loc=e.g.l;last=e.t;}
        if(!init[k] || seen[k]!=e.u){
            init[k]=true;seen[k]=e.u;users[k]++;
            Time dt=T-e.t;
            if(dt<=DAY) today[k]++;
            if(dt<=7*DAY){
                recent[k]++;
                pop+=(k==2?6:k==1?3:1)*expf(-float(dt)/(3*DAY));
            }
        }
    }
};
struct Past {
    int views=0,favs=0,sessions=0,rank=0;
    Time last=LLONG_MIN,first=LLONG_MAX,view=LLONG_MIN,fav=LLONG_MIN;
    void add(const Event& e){
        if(e.k==2) return;
        if(!sessions || e.t-last>H/2) sessions++;
        last=e.t;first=min(first,e.t);
        if(e.k){favs++;fav=e.t;}else{views++;view=e.t;}
    }
};
struct Edge {
    int n[3]{},short_n[3]{},prev[3]{},prev_short[3]{};
    float score(int buyers) const {
        return (n[0]+3*n[1]+6*n[2])/sqrtf(buyers+5.f);
    }
};
struct Link {int j; Edge edge;float score;};
using List=vector<Link>;
struct Graph {
    span<const Event> ev;
    Time T;
    vector<Stats>& stats;
    unordered_map<int,int>& pos;
    vector<int> next;
    unordered_map<int,List> cache;
    Graph(span<const Event> e,Time t,vector<Stats>& a,unordered_map<int,int>& p):
        ev(e),T(t),stats(a),pos(p),next(e.size(),-1){}
    void build(bool historical){
        // Обратный обход дает последнее действие покупателя каждого типа.
        for(int z=int(ev.size())-1;z>=0;--z){
            auto& e=ev[z];
            if(e.t>T) continue;
            auto it=pos.find(e.i);
            if(it==pos.end()) continue;
            auto& s=stats[it->second];
            int loc=s.loc;
            s.add(e,T);
            if(!historical) s.loc=loc;
            if(!e.k){next[z]=s.head;s.head=z;}
        }
    }
    List neighbors(int i){
        unordered_map<int,Edge> counts;
        // До 12 следующих действий, максимум один голос пользователя на тип перехода.
        for(int z=stats[i].head;z>=0;z=next[z]){
            auto& a=ev[z];
            for(int w=z+1;w<int(ev.size()) && w<=z+12;w++){
                auto& b=ev[w];
                if(b.u!=a.u || b.t>T || b.t-a.t>DAY) break;
                if(b.t==a.t || b.i==a.i) continue;
                auto it=pos.find(b.i);
                if(it==pos.end()) continue;
                auto& x=counts[it->second];
                int k=b.k;
                bool new_user=!x.n[k] || x.prev[k]!=a.u;
                if(new_user){x.n[k]++;x.prev[k]=a.u;}
                if(abs(b.t-a.t)<=H && (!x.short_n[k] || x.prev_short[k]!=a.u)){
                    x.short_n[k]++;x.prev_short[k]=a.u;
                }
            }
        }
        List r;
        for(auto& [j,x]:counts){
            float score=x.score(stats[j].users[0]);
            if(score>0) r.push_back({j,x,score});
        }
        size_t lim=min(size_t(100),r.size());
        partial_sort(r.begin(),r.begin()+lim,r.end(),[&](auto& a,auto& b){
            return a.score==b.score?stats[a.j].id<stats[b.j].id:a.score>b.score;
        });
        r.resize(lim);return r;
    }
    const List& get(int i){
        if(!cache.count(i)){
            if(cache.size()>=3000) cache.clear();
            cache.emplace(i,neighbors(i));
        }
        return cache.at(i);
    }
};
struct Signal {
    int anchor=0,other=0,local=0;
    float sim=0,rr=0,best=0;
    Edge edge;
};
struct Row {
    int j;
    float score;
};
struct TreeNode {int feature,left,right;double value;};
using Forest=vector<vector<TreeNode>>;
using Features=vector<float>;

Forest load_model(const string& file){
    ifstream in(file);
    if(!in) throw runtime_error("missing ranker");
    Forest trees;
    int n;
    while(in>>n){
        if(n<1) throw runtime_error("invalid node count");
        auto& tree=trees.emplace_back(n);
        for(auto& x:tree) in>>x.feature>>x.left>>x.right>>x.value;
        if(!in) throw runtime_error("invalid tree");
    }
    if(!in.eof() || trees.empty()) throw runtime_error("invalid model");
    return trees;
}
double predict(const Forest& trees,const Features& f){
    double sum=0;
    for(const auto& tree:trees){
        int j=0;
        while(tree.at(j).feature>=0){
            auto& x=tree[j];
            j=f.at(x.feature)<=x.value?x.left:x.right;
        }
        sum+=tree[j].value;
    }
    return sum;
}
