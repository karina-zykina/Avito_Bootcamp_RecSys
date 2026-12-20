#pragma once
#include "signals.h"
struct Policy {
    int anchor;
    const unordered_map<int,int>& pos; // Только активные из одной разрешенной группы.
    unordered_set<int> blocked;
    int available() const {
        // Якорь можно восстановить по просмотру, даже если его нет в каталоге.
        int n=int(pos.size())-int(pos.count(anchor));
        for(int i:blocked) if(i!=anchor && pos.count(i)) --n;
        return n;
    }
    bool allows(int id) const {return id!=anchor && pos.count(id) && !blocked.count(id);}
};
struct Group {
    vector<Stats> items;
    unordered_map<int,int> pos;
    vector<int> popular;
    unordered_map<int,vector<int>> local;
    void add(int i,int l){
        if(pos.emplace(i,items.size()).second) items.push_back({i,l});
    }
    void order(){
        popular.resize(items.size());iota(popular.begin(),popular.end(),0);
        sort(popular.begin(),popular.end(),[&](int a,int b){
            auto& x=items[a];auto& y=items[b];
            return x.pop!=y.pop?x.pop>y.pop:x.id<y.id;
        });
        for(int i:popular){
            auto& x=items[i];
            local[x.loc].push_back(i);
        }
        for(int j=0;j<int(items.size());j++) items[popular[j]].rank=j+1;
    }
};
float inv(int r){return r?10.f/(9+r):0;}
float hours(Time T,Time t){return t==LLONG_MIN?999.f:float(T-t)/H;}
struct Pool {
    Group& g;
    Graph& graph;
    Request q;
    Policy policy;
    Time T;
    unordered_map<int,Past> past;
    vector<int> recent;
    unordered_map<int,Signal> sig;
    vector<Row> rows;
    Pool(Group& group,Graph& gr,Request req,span<const Event> hist,span<const Query> contacts):
        g(group),graph(gr),q(req),policy{req.q.i,g.pos,{}},T(gr.T){
        for(auto c:contacts) if(c.t<=T) policy.blocked.insert(c.i);
        for(auto& e:hist) if(e.t<=T && e.k!=2) past[e.i].add(e);
        for(auto& [i,p]:past) if(i!=q.q.i && g.pos.count(i)) recent.push_back(i);
        sort(recent.begin(),recent.end(),[&](int a,int b){
            return past[a].last!=past[b].last?past[a].last>past[b].last:a<b;
        });
        for(int j=0;j<int(recent.size());j++) past[recent[j]].rank=j+1;
    }
    // В обоих вариантах бюджет одинаковый. Популярность дает достаточно
    // разрешенных кандидатов даже без истории или соседей опорного товара.
    void generate(const unordered_map<int,int>* collaborative=nullptr, float cf_weight=.45f){
        constexpr size_t budget=100;
        sig.clear();
        rows.clear();
        if(collaborative) for(auto [j,_]:*collaborative) sig[j];
        size_t n=0;
        for(int j:g.popular){
            if(!policy.allows(g.items[j].id)) continue;
            sig[j];
            if(++n==budget) break;
        }
        int local_rank=0;
        for(int j:g.local[q.g.l]){
            sig[j].local=++local_rank;
            if(local_rank==100) break;
        }
        for(int id:recent) sig[g.pos.at(id)];
        if(g.pos.count(q.q.i)){
            int r=0;
            for(auto& y:graph.get(g.pos.at(q.q.i))){
                auto& x=sig[y.j];
                x.anchor=++r;
                x.sim=y.score;
                x.edge=y.edge;
            }
        }
        // Три последних разных объявления уточняют текущий интерес.
        int used=0;
        for(int i:recent){
            float decay=expf(-hours(T,past[i].last)/72);
            int r=0;
            for(auto& y:graph.get(g.pos.at(i))){
                auto& x=sig[y.j];++r;
                x.rr+=inv(r)*decay;x.best=max(x.best,y.score*decay);
                if(!x.other || x.other>r) x.other=r;
            }
            if(++used==3) break;
        }
        for(auto& [j,x]:sig){
            auto& a=g.items[j];
            if(!policy.allows(a.id)) continue;
            float score=0.25f*inv(a.rank)+0.4f*inv(x.local)+inv(x.anchor)+0.45f*x.rr;
            if(collaborative && collaborative->count(j)) score+=cf_weight*inv(collaborative->at(j));
            if(past.count(a.id)){
                auto& p=past[a.id];
                score+=2.5f*inv(p.rank)+0.75f*(p.favs>0)+0.3f*expf(-hours(T,p.last)/24);
            }
            rows.push_back({j,score});
        }
        auto end=rows.begin()+min(budget,rows.size());
        partial_sort(rows.begin(),end,rows.end(),[&](auto a,auto b){
            return a.score!=b.score?a.score>b.score:g.items[a.j].id<g.items[b.j].id;
        });
        rows.erase(end,rows.end());
    }
    Features features(Row row,int rank){
        auto& a=g.items[row.j];auto& x=sig.at(row.j);
        auto it=past.find(a.id);Past p=it==past.end()?Past{}:it->second;
        Features f={row.score,float(rank),a.pop,inv(a.rank),float(a.loc==q.g.l),
            hours(T,a.first==LLONG_MAX?LLONG_MIN:a.first),hours(T,a.last),
            (a.users[2]+1.f)/(a.users[0]+30.f),(a.users[1]+1.f)/(a.users[0]+10.f),
            float(p.views),float(p.favs),float(p.sessions),hours(T,p.last),hours(T,p.view),
            hours(T,p.fav),inv(p.rank),float(p.last>q.q.t),hours(T,q.q.t),float(past.size()),
            inv(x.anchor),x.sim,inv(x.other),x.rr,x.best,inv(x.local),float(g.items.size())};
        for(int k=0;k<3;k++){
            f.push_back(a.users[k]);f.push_back(a.recent[k]);f.push_back(a.today[k]);
            f.push_back(x.edge.n[k]);f.push_back(x.edge.short_n[k]);
        }
        return f;
    }
};
