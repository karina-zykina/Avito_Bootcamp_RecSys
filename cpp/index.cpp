#include "common.h"
// Индекс меняющих группу ID нужен для исторического ассортимента.
// Факт изменения в будущем никогда не используется в признаках или фильтре.
int main(){
    vector<int> ids;
    ids.reserve(40000000);
    for(int s=0;s<128;s++){
        auto v=readbin<Event>("history"+to_string(s));
        sort(v.begin(),v.end(),[](auto& a,auto& b){
            return tie(a.g.m,a.g.r,a.u,a.t,a.i,a.k,a.g.l)<tie(b.g.m,b.g.r,b.u,b.t,b.i,b.k,b.g.l);
        });
        v.erase(unique(v.begin(),v.end(),[](auto& a,auto& b){return !memcmp(&a,&b,sizeof(a));}),v.end());
        savebin("sorted",v);
        filesystem::rename("work/sorted.bin","work/history"+to_string(s)+".bin");
        vector<int> tmp;
        for(size_t a=0,b;a<v.size();a=b){
            tmp.clear();
            for(b=a;b<v.size() && v[b].g.group()==v[a].g.group();b++) tmp.push_back(v[b].i);
            sort(tmp.begin(),tmp.end());
            ids.insert(ids.end(),tmp.begin(),unique(tmp.begin(),tmp.end()));
        }
    }
    sort(ids.begin(),ids.end());
    unordered_set<int> moving;
    for(size_t j=1;j<ids.size();j++) if(ids[j]==ids[j-1]) moving.insert(ids[j]);
    cout<<"item groups "<<ids.size()<<" moving "<<moving.size()<<endl;
    vector<int>().swap(ids);
    vector<Event> changes;
    for(int s=0;s<128;s++){
        auto v=readbin<Event>("history"+to_string(s));
        for(auto& e:v) if(moving.count(e.i)) changes.push_back(e);
    }
    cout<<"events for moving items "<<changes.size()<<endl;
    savebin("changes",changes);
}
