// Отдельный аудит знаменателя. Будущие сообщения используются только для
// подсчёта целей, результат не поступает в генератор и ранжировщик.
#include "common.h"

struct Cut {
    Time t;
    unordered_map<int,Meta> moved;
    ofstream out;
    long long total=0;
    Cut(int d,Time cutoff):t(cutoff-DAY*d),out("work/gap_d"+to_string(d)+".txt"){
        unordered_map<int,Time> latest;
        for(auto& e:readbin<Event>("changes")) if(e.t<=t){
            if(!latest.count(e.i) || latest[e.i]<e.t){latest[e.i]=e.t;moved[e.i]=e.g;}
            else if(latest[e.i]==e.t && moved[e.i].group()!=e.g.group()) moved[e.i].r=NA;
        }
    }
    bool same(int i,Key group) const {
        auto it=moved.find(i);
        return it==moved.end() || it->second.group()==group;
    }
};

int main(int argc,char** argv){
    vector<Cut> cuts;
    for(int i=2;i<argc;i++) cuts.emplace_back(stoi(argv[i]),stoll(argv[1]));
    unordered_map<Key,Time> first_msg;
    for(auto c:readbin<Query>("contacts")){
        auto [it,ok]=first_msg.emplace(pairkey(c.u,c.i),c.t);
        it->second=min(it->second,c.t);
    }
    long long active=0,unseen=0,observed=0,missing=0;
    for(int s=0;s<128;s++){
        auto v=readbin<Event>("history"+to_string(s));
        unordered_map<int,Key> catalog;
        for(auto x:readbin<Item>("catalog"+to_string(s))) if(x.g.r!=NA) catalog[x.id]=x.g.group();
        active+=catalog.size();
        unordered_set<int> matched;
        for(size_t a=0,b;a<v.size();a=b){
            Key group=v[a].g.group();
            unordered_map<int,Time> first;
            for(b=a;b<v.size() && v[b].g.group()==group;b++){
                auto& e=v[b];
                auto [it,ok]=first.emplace(e.i,e.t);
                it->second=min(it->second,e.t);
            }
            if(v[a].g.r==NA) continue;
            observed+=first.size();
            for(auto& [i,t]:first){
                if(catalog.count(i) && catalog.at(i)==group) matched.insert(i);
                else missing++;
            }
            for(size_t lo=a,hi;lo<b;lo=hi){
                for(hi=lo;hi<b && v[hi].u==v[lo].u;hi++);
                int u=v[lo].u;
                for(auto& cut:cuts){
                    Time t=cut.t;
                    if(v[lo].t>t || v[hi-1].t<t-6*H) continue;
                    const Event* anchor=nullptr;
                    for(size_t j=lo;j<hi && v[j].t<=t;j++){
                        auto& e=v[j];
                        if(e.k || e.t<t-6*H || !cut.same(e.i,group)) continue;
                        if(!anchor || e.t>anchor->t || (e.t==anchor->t && e.i<anchor->i)) anchor=&e;
                    }
                    if(!anchor) continue;
                    cut.total++;
                    unordered_set<int> known,cold;
                    for(size_t j=lo;j<hi && v[j].t<=t+DAY;j++){
                        auto& e=v[j];
                        if(e.k!=2 || e.t<=t || anchor->i==e.i || !cut.same(e.i,group)) continue;
                        if(first_msg.at(pairkey(u,e.i))<=t) continue;
                        // Принадлежность ранее невидимого объявления к группе
                        // известна лишь по будущему сообщению. Это сценарий
                        // чувствительности, активность на срезе не доказана.
                        (first.at(e.i)<=t ? known : cold).insert(e.i);
                    }
                    if(!known.empty() || !cold.empty())
                        cut.out<<u<<" "<<anchor->i<<" "<<known.size()<<" "<<cold.size()<<"\n";
                }
            }
        }
        unseen+=catalog.size()-matched.size();
        if(s%16==15) cout<<s+1<<" shards"<<endl;
    }
    cout<<"catalog unseen observed missing "<<active<<" "<<unseen<<" "<<observed<<" "<<missing<<endl;
    for(auto& c:cuts){
        c.out.close();
        if(!c.out) throw runtime_error("audit write");
        cout<<c.t<<" "<<c.total<<" queries"<<endl;
    }
}
