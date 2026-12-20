#include "snapshot.h"

// Сверяем уже записанные строки с исходным каталогом и всеми контактами.
// Здесь нет оценок модели и кешированных списков кандидатов.
int main(int argc,char** argv){
    if(argc!=7 || string(argv[1])!="check_main" || stoi(argv[4])!=128)
        throw runtime_error("expected check_main prefix cutoff 128 1 none");
    const string prefix="work/"+string(argv[2]);
    const Time T=stoll(argv[3]);
    Snapshot snap(T,false);
    auto selection=readbin<int>("main_indices");
    ifstream input("work/check.txt");
    if(!input) throw runtime_error("missing answers");
    vector<vector<int>> supplied;
    int n;
    while(input>>n){
        if(n<0 || n>10) throw runtime_error("invalid length");
        auto& ids=supplied.emplace_back(n);
        for(int& i:ids) if(!(input>>i)) throw runtime_error("invalid id");
    }
    if(!input.eof() || count_if(selection.begin(),selection.end(),[](int i){return i>=0;})!=
       ptrdiff_t(supplied.size())) throw runtime_error("invalid answer count");
    vector<bool> seen(supplied.size());
    int checked=0,shorts=0;
    for(int s=0;s<128;s++){
        unordered_map<Key,vector<Request>> requests;
        unordered_map<Key,Group> groups;
        for(auto r:readbin<Request>("request"+to_string(s))){
            r.idx=selection.at(r.idx);
            if(r.idx>=0) requests[r.g.group()].push_back(r);
        }
        for(auto x:readbin<Item>("catalog"+to_string(s))){
            auto k=x.g.group();
            if(requests.count(k)) groups[k].add(x.id,x.g.l);
        }
        for(auto& [key,req]:requests){
            auto& g=groups[key];
            for(const auto& r:req){
                if(seen.at(r.idx)) throw runtime_error("duplicate request");
                seen[r.idx]=true;
                const auto& ids=supplied.at(r.idx);
                Policy policy{r.q.i,g.pos,{}};
                for(auto c:snap.messages(r.q.u)) if(c.t<=T) policy.blocked.insert(c.i);
                if(Truth(ids.begin(),ids.end()).size()!=ids.size()) throw runtime_error("duplicates");
                for(int id:ids) if(!policy.allows(id)) throw runtime_error("forbidden");
                if(ids.size()<10){
                    ++shorts;
                    if(int(ids.size())!=policy.available()) throw runtime_error("short");
                }
                ++checked;
            }
        }
    }
    ofstream summary(prefix+".meta");
    summary<<checked<<" 0 "<<shorts<<" 0\n";
    if(!summary.flush()) throw runtime_error("write error");
    cout<<"checked "<<checked<<" short "<<shorts<<endl;
}
