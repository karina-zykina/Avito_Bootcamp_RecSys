#include "snapshot.h"
#include "personal_recs.h"

int main(int argc,char** argv){
    // Для ListMLE используем одинаковый вес соседей на обучении и при выдаче.
    bool test=argc==8;
    bool listwise=(argc==5 && string(argv[4])=="listmle") ||
                  (test && string(argv[5])=="listmle");
    if(argc!=4 && !test && !listwise) throw runtime_error("expected slice or prediction arguments");
    if(test && (stoi(argv[6])<0 || stoi(argv[7])<=0 || stoi(argv[6])>=stoi(argv[7]) ||
        (!listwise && string(argv[5])!="base" && string(argv[5])!="cf"))) throw runtime_error("invalid prediction arguments");
    string prefix="work/"+string(argv[1]);
    Time T=stoll(argv[2]);
    int sample=stoi(argv[3]);
    Forest model;
    vector<int> selection;
    ofstream data,expanded,output(prefix+".txt");
    if(test){
        if(listwise){
            data.exceptions(ios::badbit | ios::failbit);
            data.open(prefix+".bin",ios::binary);
        }else{
            model=load_model(argv[4]);
            if(model.empty()) throw runtime_error("model");
        }
        selection=readbin<int>("main_indices");
    }else{
        data.exceptions(ios::badbit | ios::failbit);
        expanded.exceptions(ios::badbit | ios::failbit);
        data.open(prefix+".bin",ios::binary);
        expanded.open(prefix+"_cf.bin",ios::binary);
    }
    Snapshot snap(T,!test);
    int total=0,positive=0,shorts=0,noseed=0;
    for(int s=test?stoi(argv[6]):0;s<128;s+=test?stoi(argv[7]):1){
        auto events=readbin<Event>("history"+to_string(s));
        unordered_map<Key,vector<Request>> requests;
        unordered_map<Key,vector<Item>> catalog;
        if(test){
            for(auto r:readbin<Request>("request"+to_string(s))){
                r.idx=selection.at(r.idx);
                if(r.idx>=0) requests[r.g.group()].push_back(r);
            }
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
                auto score=[&](bool extend){
                    auto extra=extend ? cf.ranks() : unordered_map<int,int>{};
                    p.generate(extend ? &extra : nullptr, listwise?1.f:.45f);
                    if(int(p.rows.size())!=min(allowed,100)) throw runtime_error("incomplete recs pool");
                    vector<pair<double,int>> scores;
                    int rank=0;
                    for(auto row:p.rows){
                        int id=g.items[row.j].id;
                        auto f=rec_features(p,row,++rank,cf,personal);
                        if(test && listwise){
                            data.write((char*)&id,sizeof(int));
                            data.write((char*)f.data(),sizeof(float)*f.size());
                        }else if(test) scores.emplace_back(-predict(model,f),id);
                        else{
                            // Оба варианта сохраняют один формат. ID, ранг и метка
                            // остаются целыми, за ними идет 61 вещественный признак.
                            int header[]={id,rank,int(truth.count(id))};
                            auto& out=extend ? expanded : data;
                            out.write((char*)header,sizeof(header));
                            out.write((char*)f.data(),sizeof(float)*f.size());
                        }
                    }
                    if(test && listwise) output<<q.idx<<" "<<p.rows.size();
                    else if(test){
                        sort(scores.begin(),scores.end());
                        output<<q.idx;
                        for(int k=0;k<min(10,int(scores.size()));k++) output<<" "<<scores[k].second;
                    }
                };
                if(test) score(listwise || string(argv[5])=="cf");
                else {if(!listwise) score(false);score(true);}
                output<<"\n";
            }
        }
        if(s%16==15) cout<<s+1<<" shards "<<total<<" queries "<<positive<<" positives"<<endl;
    }
    if(data.is_open()) data.close();
    if(expanded.is_open()) expanded.close();
    output.close();
    if(!output) throw runtime_error("write error");
    ofstream summary(prefix+".meta");
    summary<<total<<" "<<positive<<" "<<shorts<<" "<<noseed<<"\n";
}
