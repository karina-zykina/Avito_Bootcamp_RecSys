#pragma once
#include "pool.h"
using Truth=unordered_set<int>;

struct Snapshot {
    Time T;
    unordered_map<int,Meta> moved;
    unordered_map<int,Time> multi;
    vector<Query> contacts;
    explicit Snapshot(Time t):T(t){}
    Snapshot(Time t,bool validation):T(t){
        contacts=readbin<Query>("contacts");
        sort(contacts.begin(),contacts.end(),[](auto a,auto b){return a.u<b.u;});
        if(!validation) return;
        ifstream in("work/categories.bin",ios::binary);
        int u;Time at;
        while(in.read((char*)&u,4)){
            in.read((char*)&at,8);
            if(at<=T) multi[u]=at;
        }
        unordered_map<int,Time> latest;
        for(auto& e:readbin<Event>("changes")) if(e.t<=T){
            if(!latest.count(e.i) || latest[e.i]<e.t){latest[e.i]=e.t;moved[e.i]=e.g;}
            else if(latest[e.i]==e.t && moved[e.i].group()!=e.g.group()) moved[e.i].r=NA;
        }
    }
    span<const Query> messages(int u){
        auto lo=lower_bound(contacts.begin(),contacts.end(),u,[](auto& c,int x){return c.u<x;});
        auto hi=lo;while(hi!=contacts.end() && hi->u==u) ++hi;
        return {lo,hi};
    }
};
// В ev одна микрокатегория и один регион. Сначала выбираем опорный
// просмотр по истории и только потом, в вызывающем коде, строим цели.
vector<Request> restore(span<const Event> ev,Group& g,const Snapshot& snap,int sample){
    vector<Request> req;
    for(size_t a=0,b;a<ev.size();a=b){
        int u=ev[a].u;
        // Отрицательный делитель выбирает дополнение к прежней выборке.
        if(!sample) throw runtime_error("invalid sample");
        bool selected=((unsigned(u)*2654435761U)%abs(sample)==0)==(sample>0);
        const Event* last=nullptr;
        for(b=a;b<ev.size() && ev[b].u==u;b++){
            auto& e=ev[b];
            if(e.t>snap.T) continue;
            auto it=snap.moved.find(e.i);
            if(it!=snap.moved.end() && it->second.group()!=e.g.group()) continue;
            g.add(e.i,e.g.l);
            if(!selected || e.k || e.t<snap.T-6*H) continue;
            if(!last || e.t>last->t || (e.t==last->t && e.i<last->i)) last=&e;
        }
        if(last) req.push_back({{last->t,u,last->i},last->g,-1});
    }
    return req;
}
