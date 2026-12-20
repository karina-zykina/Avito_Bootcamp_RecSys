#pragma once
#include "pool.h"

// Индекс сообщений строится один раз на группу. Объявление, по которому
// покупатель уже написал, может служить ключом поиска, но не рекомендацией.
struct MessageIndex {
    unordered_map<int,vector<int>> by_item;
    void build(const Graph& graph){
        for(int z=0;z<int(graph.ev.size());z++){
            auto& e=graph.ev[z];
            if(e.k==2 && e.t<=graph.T && graph.pos.count(e.i)) by_item[e.i].push_back(z);
        }
    }
};

struct Evidence {
    array<float,4> item{},user{},messages{};
};
struct Collaborative {
    unordered_map<int,Evidence> votes;
    struct Match { float sim=0; int end=0,overlap=0; };
    Pool& p;
    span<const Event> ev;
    unordered_map<int,Match> matches;
    explicit Collaborative(Pool& pool):p(pool),ev(p.graph.ev){}

    // У самых популярных ключей ограничиваем число свежих покупателей.
    // События в индексе уже отсортированы по покупателю и времени.
    vector<int> unique_recent(const vector<int>& positions,int limit){
        vector<int> out;
        for(int z:positions){
            if(ev[z].u==p.q.q.u) continue;
            if(!out.empty() && ev[out.back()].u==ev[z].u) out.back()=z;
            else out.push_back(z);
        }
        int n=min(limit,int(out.size()));
        partial_sort(out.begin(),out.begin()+n,out.end(),[&](int a,int b){
            return ev[a].t!=ev[b].t ? ev[a].t>ev[b].t : ev[a].u<ev[b].u;
        });
        out.resize(n);
        return out;
    }
    // Совместные действия в окрестности просмотра другого покупателя.
    // Один голос на объявление. Вес голоса снижается в длинных историях.
    void seed(int id,float interest){
        auto& a=p.g.items[p.g.pos.at(id)];
        vector<int> positions;
        for(int z=a.head;z>=0;z=p.graph.next[z]) positions.push_back(z);
        float norm=interest/sqrtf(a.users[0]+3.f);
        for(int z:unique_recent(positions,120)){
            auto& e=ev[z];
            int l=z,h=z;
            while(l>0 && z-l<20 && ev[l-1].u==e.u && e.t-ev[l-1].t<=DAY) --l;
            while(h+1<int(ev.size()) && h-z<20 && ev[h+1].u==e.u &&
                  ev[h+1].t<=p.T && ev[h+1].t-e.t<=DAY) ++h;
            float w=norm*exp2f(-hours(p.T,e.t)/168)/sqrtf(h-l+1);
            auto& m=matches[e.u];
            m.sim+=w;
            if(!m.overlap++ || ev[m.end].t<e.t) m.end=z;
            unordered_map<int,float> actions;
            for(int k=l;k<=h;k++){
                auto& b=ev[k];
                if(b.i==id || !p.policy.allows(b.i)) continue;
                float v=(b.k==2?4.f:b.k==1?2.f:1.f)*exp2f(-float(abs(b.t-e.t))/(6*H));
                auto& best=actions[p.g.pos.at(b.i)];
                best=max(best,v);
            }
            for(auto [j,v]:actions){
                auto& x=votes[j].item;
                float weighted=w*v;
                x[0]+=weighted/sqrtf(p.g.items[j].users[0]+3.f);
                x[1]+=weighted;
                x[2]=max(x[2],weighted);
                x[3]+=1;
            }
        }
    }
    void users(){
        // Ищем продолжение интереса у похожих покупателей. Вес растет
        // при совпадении нескольких товаров, особенно редких.
        vector<pair<float,int>> top;
        for(auto& [u,m]:matches) top.emplace_back(-m.sim*sqrtf(m.overlap),u);
        int n=min(80,int(top.size()));
        partial_sort(top.begin(),top.begin()+n,top.end());
        for(int k=0;k<n;k++){
            auto [negative,u]=top[k];
            auto& m=matches.at(u);
            auto& seed=ev[m.end];
            unordered_map<int,int> strongest;
            for(int z=m.end+1;z<int(ev.size()) && z<=m.end+48;z++){
                auto& b=ev[z];
                if(b.u!=u || b.t>p.T || b.t-seed.t>DAY) break;
                if(b.t<=seed.t || b.i==seed.i || !p.policy.allows(b.i)) continue;
                int& kind=strongest[p.g.pos.at(b.i)];
                kind=max(kind,b.k);
            }
            for(auto [j,kind]:strongest){
                auto& x=votes[j].user;
                float w=-negative/sqrtf(p.g.items[j].users[0]+3.f);
                x[0]+=w*(kind==2?6:kind==1?3:1);
                if(kind==2) x[1]+=w;
                if(kind==1) x[2]+=w;
                x[3]=max(x[3],float(m.overlap));
            }
        }
    }
    void contacts(span<const Event> hist,const MessageIndex& index){
        int used=0;
        for(auto it=hist.rbegin();it!=hist.rend() && used<3;++it){
            if(it->t>p.T || it->k!=2 || !index.by_item.count(it->i)) continue;
            if(p.T-it->t>7*DAY) break;
            ++used;
            float weight=exp2f(-hours(p.T,it->t)/72);
            for(int z:unique_recent(index.by_item.at(it->i),120)){
                auto& a=ev[z];
                int l=z;
                while(l>0 && z-l<80 && ev[l-1].u==a.u && a.t-ev[l-1].t<=7*DAY) --l;
                unordered_set<int> seen;
                for(int h=l;h<int(ev.size()) && h<=z+80;h++){
                    auto& b=ev[h];
                    if(b.u!=a.u || b.t>p.T || b.t-a.t>7*DAY) break;
                    if(b.k!=2 || !p.policy.allows(b.i) || !seen.insert(b.i).second) continue;
                    int j=p.g.pos.at(b.i);
                    auto& x=votes[j].messages;
                    float w=weight*exp2f(-float(abs(b.t-a.t))/DAY);
                    x[0]+=w/sqrtf(p.g.items[j].users[2]+1.f);
                    x[1]+=w;
                    if(b.t>a.t) x[2]+=w;
                    x[3]+=1;
                }
            }
        }
    }
    void fit(span<const Event> hist,const MessageIndex& index){
        if(p.g.pos.count(p.q.q.i)) seed(p.q.q.i,1);
        int n=0;
        for(int i:p.recent){
            auto& past=p.past.at(i);
            seed(i,(past.favs?1.5f:1.f)*exp2f(-hours(p.T,past.last)/72));
            if(++n==7) break;
        }
        users();
        contacts(hist,index);
    }
    // Дополнительный список из трех коллаборативных источников.
    unordered_map<int,int> ranks() const {
        unordered_map<int,float> scores;
        for(auto channel:{&Evidence::item,&Evidence::user,&Evidence::messages}){
            vector<pair<float,int>> top;
            for(auto& [j,e]:votes) if((e.*channel)[0]>0)
                top.emplace_back(-(e.*channel)[0],p.g.items[j].id);
            int n=min(100,int(top.size()));
            partial_sort(top.begin(),top.begin()+n,top.end());
            for(int i=0;i<n;i++) scores[top[i].second]+=inv(i+1);
        }
        vector<pair<float,int>> order;
        for(auto [id,score]:scores) order.emplace_back(-score,id);
        sort(order.begin(),order.end());
        unordered_map<int,int> ranks;
        for(int i=0;i<min(100,int(order.size()));i++) ranks[p.g.pos.at(order[i].second)]=i+1;
        return ranks;
    }
};
