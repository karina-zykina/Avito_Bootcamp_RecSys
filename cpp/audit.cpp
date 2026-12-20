#include "common.h"
struct Info {
    int n=0,cat=0;
    Time second=LLONG_MAX,first=LLONG_MAX;
    void add(const Event& e){
        n++;
        if(e.t<first){
            if(n>1 && cat!=e.g.m) second=first;
            first=e.t; cat=e.g.m;
        }else if(cat!=e.g.m) second=min(second,e.t);
    }
};
int main(int argc,char** argv){
    Time T=stoll(argv[1]);
    vector<Item> cat;
    cat.reserve(19000000);
    unordered_map<Key,int> groups;
    for(int s=0;s<128;s++){
        auto v=readbin<Item>("catalog"+to_string(s));
        for(auto x:v){
            cat.push_back(x);
            if(x.g.r!=NA) groups[x.g.group()]++;
        }
    }
    vector<int> counts;
    for(auto [_,n]:groups) counts.push_back(n);
    if(counts.empty()) throw runtime_error("no catalog groups with a known region");
    sort(counts.begin(),counts.end());
    cout<<"groups small median p95 max "<<counts.size()<<" "<<lower_bound(counts.begin(),counts.end(),11)-counts.begin()<<" "<<counts[counts.size()/2]<<" "<<counts[counts.size()*95/100]<<" "<<counts.back()<<endl;
    sort(cat.begin(),cat.end(),[](auto a,auto b){return unsigned(a.id)<unsigned(b.id);});
    vector<int> offsets((1<<22)+1);
    for(int j=0;j<int(cat.size());j++){
        if(j && cat[j-1].id==cat[j].id) throw runtime_error("catalog duplicate");
        offsets[(unsigned(cat[j].id)>>10)+1]++;
    }
    partial_sum(offsets.begin(),offsets.end(),offsets.begin());
    auto finditem=[&](int i)->Meta*{
        int b=unsigned(i)>>10;
        for(int j=offsets[b];j<offsets[b+1];j++) if(cat[j].id==i) return &cat[j].g;
        return nullptr;
    };
    auto qs=readbin<Query>("queries");
    unordered_map<Key,int> bypair;
    unordered_map<int,Info> users;
    vector<int> exact(qs.size()),later(qs.size()),diff(qs.size());
    vector<Meta> view(qs.size(),{0,NA,0});
    unordered_map<int,pair<Time,Meta>> last;
    for(int j=0;j<int(qs.size());j++){
        if(!bypair.emplace(pairkey(qs[j].u,qs[j].i),j).second) throw runtime_error("duplicate query pair");
        auto a=finditem(qs[j].i);
        if(!a || a->r==NA) last[qs[j].i]={LLONG_MIN,{0,NA,0}};
    }
    vector<Query> contacts;
    long long missing=0,changed=0,loc=0,views=0,dup=0;
    for(int s=0;s<128;s++){
        auto v=readbin<Event>("history"+to_string(s));
        sort(v.begin(),v.end(),[](auto& a,auto& b){
            return tie(a.u,a.t,a.i,a.k,a.g.m,a.g.r,a.g.l)<tie(b.u,b.t,b.i,b.k,b.g.m,b.g.r,b.g.l);
        });
        int u=0;
        Info *info=nullptr;
        for(auto& e:v){
            if(e.t>T) continue;
            if(&e!=v.data() && !memcmp(&e,&e-1,sizeof(e))) dup++;
            if(!info || u!=e.u) info=&users[u=e.u];
            info->add(e);
            auto a=finditem(e.i);
            if(!a) missing++;
            else {changed+=a->group()!=e.g.group();loc+=a->l!=e.g.l;}
            if(e.k==2) contacts.push_back({e.t,e.u,e.i});
            if(!a || a->r==NA){
                auto it=last.find(e.i);
                if(it!=last.end() && e.g.r!=NA){
                    auto& [t,g]=it->second;
                    if(e.t>t){t=e.t;g=e.g;}
                    else if(e.t==t && g.group()!=e.g.group()) g.r=NA;
                }
            }
            if(e.k || e.t<T-6*H) continue;
            views++;
            auto it=bypair.find(pairkey(e.u,e.i));
            if(it==bypair.end()) continue;
            int j=it->second;
            if(e.t==qs[j].t){
                exact[j]++;
                view[j]=e.g;
                diff[j]=a && (a->group()!=e.g.group() || a->l!=e.g.l);
            }
            if(e.t>qs[j].t) later[j]=1;
        }
    }
    cout<<"history missing changed_group changed_location duplicates views6h "<<missing<<" "<<changed<<" "<<loc<<" "<<dup<<" "<<views<<endl;
    savebin("contacts",contacts);
    vector<int> activity;
    ofstream out("work/categories.bin",ios::binary);
    for(auto& [u,x]:users){
        activity.push_back(x.n);
        out.write((char*)&u,4);out.write((char*)&x.second,8);
    }
    sort(activity.rbegin(),activity.rend());
    cout<<"users "<<users.size()<<" top ";
    for(int j=0;j<min(10,int(activity.size()));j++) cout<<activity[j]<<" ";
    cout<<endl;
    vector<Request> req[128];
    int absent=0,no_region=0,unmatched=0,mismatch=0,unknown=0,notlast=0;
    ofstream unknowns("work/unknown.txt");
    for(int j=0;j<int(qs.size());j++){
        auto q=qs[j];
        auto a=finditem(q.i);
        absent+=!a; no_region+=a && a->r==NA;
        unmatched+=!exact[j];mismatch+=diff[j];notlast+=later[j];
        Meta g=a && a->r!=NA?*a:view[j];
        if(g.r==NA) g=last.at(q.i).second;
        if(g.r==NA){unknown++;unknowns<<j<<"\n";continue;}
        req[g.shard()].push_back({q,g,j});
    }
    for(int s=0;s<128;s++) savebin("request"+to_string(s),req[s]);
    cout<<"requests absent null_region unmatched mismatch unknown notlast "<<absent<<" "<<no_region<<" "<<unmatched<<" "<<mismatch<<" "<<unknown<<" "<<notlast<<endl;
}
