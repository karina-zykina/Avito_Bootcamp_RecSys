#include "snapshot.h"
#include "personal_recs.h"

int main(int argc,char** argv){
    // Обучение: prefix T sample [listmle]. Прогноз: prefix T pool part parts.
    const bool test=argc==6;
    if(!test && argc!=4 && argc!=5) throw runtime_error("invalid arguments");
    const string mode=test ? argv[3] : argc==5 ? argv[4] : "base";
    const bool listwise=mode=="listmle";
    if(!listwise && mode!="base" && !(test && mode=="cf")) throw runtime_error("invalid pool");
    const int first=test ? stoi(argv[4]) : 0, step=test ? stoi(argv[5]) : 1;
    if(first<0 || first>=step) throw runtime_error("invalid partition");
    const string prefix="work/"+string(argv[1]);
    const Time T=stoll(argv[2]);
    const int sample=test ? 1 : stoi(argv[3]);
    ofstream data,expanded,unseen,output(prefix+".txt");
    data.exceptions(ios::badbit | ios::failbit);
    expanded.exceptions(ios::badbit | ios::failbit);
    unseen.exceptions(ios::badbit | ios::failbit);
    if(test || !listwise) data.open(prefix+".bin",ios::binary);
    if(!test){
        expanded.open(prefix+"_cf.bin",ios::binary);
        unseen.open(prefix+".unseen");
    }
    Snapshot snap(T,!test);
    int total=0,positive=0,shorts=0,noseed=0;
    for(int s=first;s<128;s+=step){
        auto events=readbin<Event>("history"+to_string(s));
        unordered_map<Key,vector<Request>> requests;
        unordered_map<Key,vector<Item>> catalog;
        if(test){
            for(auto r:readbin<Request>("request"+to_string(s)))
                requests[r.g.group()].push_back(r);
            for(auto x:readbin<Item>("catalog"+to_string(s)))
                if(requests.count(x.g.group())) catalog[x.g.group()].push_back(x);
        }
        map<Key,span<const Event>> parts;
        for(size_t a=0,b;a<events.size();a=b){
            auto key=events[a].g.group();
            for(b=a;b<events.size() && events[b].g.group()==key;b++);
            if(events[a].g.r!=NA && (!test || requests.count(key))) parts[key]={events.data()+a,b-a};
        }
        for(auto& [key,_]:requests) parts.try_emplace(key);
        for(auto [key,ev]:parts){
            Group g;
            if(test) for(auto x:catalog[key]) g.add(x.id,x.g.l);
            auto req=test?move(requests[key]):restore(ev,g,snap,sample);
            if(req.empty()) continue;
            Graph graph(ev,T,g.items,g.pos);
            graph.build(!test);g.order();
            MessageIndex index;
            index.build(graph);
            for(auto q:req){
                ++total;
                auto msgs=snap.messages(q.q.u);
                auto lo=lower_bound(ev.begin(),ev.end(),q.q.u,[](auto& e,int u){return e.u<u;});
                auto hi=lo;while(hi!=ev.end() && hi->u==q.q.u) ++hi;
                Pool p(g,graph,q,{lo,hi},msgs);
                int allowed=p.policy.available();
                shorts+=allowed<10;
                Truth truth;
                if(!test){
                    // Сначала размечаем все допустимые контакты, затем ищем кандидатов.
                    for(auto c:msgs) if(target_time(c.t,T) && p.policy.allows(c.i)) truth.insert(c.i);
                    // Отдельно считаем промахи по объявлениям без истории на T.
                    // Они не меняют обучающие группы, кандидатов или их признаки.
                    Truth cold;
                    for(auto it=lo;it!=hi;++it){
                        if(it->k!=2 || !target_time(it->t,T) || it->i==q.q.i) continue;
                        if(!g.pos.count(it->i) && !snap.moved.count(it->i) && !p.policy.blocked.count(it->i))
                            cold.insert(it->i);
                    }
                    if(!cold.empty()) unseen<<q.q.u<<" "<<q.q.i<<" "<<cold.size()<<"\n";
                    if(truth.empty()) continue;
                    positive++;
                    int known=0;for(int i:truth) known+=p.past.count(i);
                    bool has=!graph.get(g.pos.at(q.q.i)).empty();
                    noseed+=!has;
                    output<<q.q.u<<" "<<q.q.i<<" "<<truth.size()<<" "<<known<<" "<<snap.multi.count(q.q.u)<<" "<<has<<" "<<allowed;
                }
                Collaborative cf(p);
                cf.fit({lo,hi},index);
                PersonalRecs personal(p,{lo,hi});
                auto write_pool=[&](bool extend){
                    auto extra=extend ? cf.ranks() : unordered_map<int,int>{};
                    p.generate(extend ? &extra : nullptr, listwise?1.f:.45f);
                    if(int(p.rows.size())!=min(allowed,100)) throw runtime_error("incomplete recs pool");
                    auto& out=extend && !test ? expanded : data;
                    int rank=0;
                    for(auto row:p.rows){
                        int id=g.items[row.j].id;
                        auto f=rec_features(p,row,++rank,cf,personal);
                        // При прогнозе меток нет. Порядок признаков одинаков для обеих моделей.
                        int header[]={id,rank,int(truth.count(id))};
                        out.write((char*)header,test ? sizeof(id) : sizeof(header));
                        out.write((char*)f.data(),sizeof(float)*f.size());
                    }
                    if(test) output<<q.idx<<" "<<p.rows.size();
                };
                if(test) write_pool(mode!="base");
                else {
                    if(!listwise) write_pool(false);
                    write_pool(true);
                }
                output<<"\n";
            }
        }
        if(s%16==15) cout<<s+1<<" shards "<<total<<" queries "<<positive<<" positives"<<endl;
    }
    if(data.is_open()) data.close();
    if(expanded.is_open()) expanded.close();
    if(unseen.is_open()) unseen.close();
    output.close();
    if(!output) throw runtime_error("write error");
    if(test) return 0;
    ofstream summary(prefix+".meta");
    summary<<total<<" "<<positive<<" "<<shorts<<" "<<noseed<<"\n";
}
