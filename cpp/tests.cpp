#include "snapshot.h"
#include "personal_recs.h"
#include <cassert>

void test_personal(){
    Meta a{2,3,7}, b{2,3,8}, c{2,3,9};
    vector<Event> ev={
        {-2*H,1,-8,a,0},{-H,1,7,b,0},{-H/3,1,-8,a,1},
        {-H/6,1,-8,a,0},{-H/12,1,3,a,2},{0,1,4,b,0},
        {1,1,9,c,0},{2,1,9,c,1},{3,1,9,c,2}};
    vector<Query> contacts={{-H/12,1,3},{3,1,9}};
    Group g;
    for(auto& e:ev) g.add(e.i,e.g.l);
    g.add(5,7);
    Graph graph(ev,0,g.items,g.pos);
    graph.build(false);
    g.order();
    Pool p(g,graph,{{0,1,4},b,0},ev,contacts);
    PersonalRecs m(p,ev), past(p,span(ev).first(6));
    for(int j:g.popular){
        assert(m.geo(j)==past.geo(j));
        assert(m.repeat(j)==past.repeat(j));
    }
    auto score=m.repeat(g.pos.at(-8));
    assert(score[0]>0 && score[0]<1 && abs(score[1]-.5f)<1e-6);
    assert(abs(score[2]-log1pf(11.f/6))<1e-6 && score[3]==1);
    assert(m.repeat(g.pos.at(7))[1]==0);
    auto loc=m.geo(g.pos.at(5));
    assert(loc[0]>0 && loc[1]>0 && loc[2]>0 && loc[3]>0);
    assert(loc==m.geo(g.pos.at(-8)));
    assert(m.geo(g.pos.at(7))[2]==0);
    assert((m.geo(g.pos.at(9))==array<float,4>{}));
    assert(!p.policy.allows(3) && p.policy.allows(9));
}

void test_collaborative(){
    Meta m{2,3,7};
    vector<Event> ev={
        {-H,1,1,m,0},{-1,1,-2,m,2},{0,1,7,m,0},
        {-H,2,-2,m,2},{-H/2,2,1,m,0},{-1,2,7,m,0},
        {0,2,8,m,2},{1,2,9,m,2},{2,2,10,m,0}
    };
    vector<Query> contacts={{-1,1,-2}};
    Group g;
    for(auto& e:ev) g.add(e.i,7);
    Graph graph(ev,0,g.items,g.pos);
    graph.build(false);g.order();
    Pool p(g,graph,{{0,1,7},m,0},span(ev).first(3),contacts);
    MessageIndex index;
    index.build(graph);
    Collaborative cf(p);
    cf.fit(span(ev).first(3),index);
    auto scores=cf.votes.at(g.pos.at(8));
    assert(scores.item[0]>0 && scores.user[1]>0 && scores.messages[0]>0);
    assert(scores.user[3]==2 && scores.messages[3]==1);
    for(int id:{-2,7,9,10}) assert(!cf.votes.count(g.pos.at(id)));
    auto extra=cf.ranks();
    assert(extra.at(g.pos.at(8))==1);
    p.generate(&extra);
    for(auto& row:p.rows) assert(p.policy.allows(g.items[row.j].id));
    Snapshot snap(0);
    Group a,b,all;
    auto x=restore(ev,a,snap,2), y=restore(ev,b,snap,-2);
    assert(x.size()==1 && y.size()==1 && x[0].q.u!=y[0].q.u);
    assert(x.size()+y.size()==restore(ev,all,snap,1).size());
}

struct Example {
    vector<int> ids;
    vector<Features> features;
    Truth truth;
    vector<int> forecast;
};
Example example(Time anchor, int future){
    Meta m{2,3,7};
    vector<Event> ev={
        {-6*H,1,-1,m,0},{-5*H,1,7,m,0},{-4*H,1,9,m,1},
        {-3*H,2,-1,m,0},{-2*H,2,7,m,0},{0,2,9,m,2},
        {1,2,future,m,0},{DAY,2,7,m,2}
    };
    vector<Query> contacts={{-25*DAY,1,6},{0,1,5},{DAY,1,future},{DAY+1,1,8},{0,2,7}};
    Group g;
    for(Item a:vector<Item>{{-1,m},{7,m},{7,m},{9,m},{5,m},{6,m},{8,m},{10,{2,4,7}},{11,{4,3,7}}})
        if(a.g.group()==m.group()) g.add(a.id,a.g.l);
    Graph graph(ev,0,g.items,g.pos);
    graph.build(false);g.order();
    Pool p(g,graph,{{anchor,1,-1},m,0},span(ev).first(3),span(contacts).first(4));
    assert(!p.policy.allows(-1) && !p.policy.allows(6) && !p.policy.allows(5));
    assert(!p.policy.allows(10) && !p.policy.allows(11) && !p.policy.allows(12));
    assert(p.policy.allows(7) && p.policy.allows(9));
    assert(g.items[g.pos.at(9)].users[2]==1);
    MessageIndex index;
    index.build(graph);
    Collaborative cf(p);
    cf.fit(span(ev).first(3),index);
    PersonalRecs personal(p,span(ev).first(3));
    auto extra=cf.ranks();
    p.generate(&extra);
    Example result;
    for(auto c:contacts)
        if(c.u==1 && target_time(c.t,0) && p.policy.allows(c.i)) result.truth.insert(c.i);
    Forest fixed={{{9,1,2,.5},{-1,0,0,.1},{-1,0,0,.9}}};
    vector<pair<double,int>> scores;
    int r=0;
    for(auto row:p.rows){
        result.ids.push_back(g.items[row.j].id);
        result.features.push_back(rec_features(p,row,++r,cf,personal));
        assert(result.features.back().size()==61);
        scores.emplace_back(-predict(fixed,result.features.back()),result.ids.back());
    }
    sort(scores.begin(),scores.end());
    for(auto [_,id]:scores) result.forecast.push_back(id);
    assert(result.ids.size()==3 && Truth(result.ids.begin(),result.ids.end())==Truth({7,8,9}));
    return result;
}
void test_missing_anchor(){
    // По просмотру известна группа, но самого товара уже нет в каталоге.
    Group g;
    for(int id:{-7,-10,8}) g.add(id,4);
    g.order();
    Graph graph({},0,g.items,g.pos);
    Pool p(g,graph,{{0,1,-1},{2,3,4},0},{},{});
    MessageIndex index;
    Collaborative cf(p);
    cf.fit({},index);
    assert(cf.ranks().empty());
    p.policy.blocked.insert(8);
    assert(p.policy.available()==2);
    p.generate();
    assert(p.rows.size()==2);
    assert(g.items[p.rows[0].j].id==-10 && g.items[p.rows[1].j].id==-7);
    p.policy.blocked={-10,-7,8};
    p.generate();
    assert(p.rows.empty() && p.policy.available()==0);
}

void test_latest_anchor(){
    Meta group{1,2,3};
    Snapshot snap(0);
    snap.moved[99]={1,4,3};
    vector<Event> ev={
        {-6*H,-2,7,group,0},{-H,-2,8,group,0},{-H,-2,-9,group,0},
        {0,-2,10,group,1},{0,-2,99,group,0},{1,-2,11,group,0},
        {-6*H-1,1,6,group,0},{0,1,8,group,2},
        {-6*H,2,4,group,0},{-H,3,7,group,0},{0,3,-4,group,0}
    };
    Group g;
    auto req=restore(ev,g,snap,1);
    assert(req.size()==3 && req[0].q.u==-2 && req[0].q.i==-9);
    assert(req[1].q.u==2 && req[1].q.t==-6*H);
    assert(req[2].q.u==3 && req[2].q.i==-4 && req[2].q.t==0);
    assert(g.pos.count(7) && !g.pos.count(99) && !g.pos.count(11));
    // У того же покупателя в другом регионе есть независимый запрос.
    vector<Event> other={{-1,-2,22,{1,4,3},0}};
    Group second;
    auto r=restore(other,second,snap,1);
    assert(r.size()==1 && r[0].q.i==22);
}
int main(){
    test_collaborative();
    test_personal();
    test_latest_anchor();
    test_missing_anchor();
    assert(!target_time(0,0) && target_time(1,0) && target_time(DAY,0) && !target_time(DAY+1,0));
    auto x=example(-6*H,7),y=example(-6*H,9),z=example(-3*H,7);
    assert(x.truth==Truth{7} && x.truth==z.truth && x.truth!=y.truth);
    assert(x.ids==y.ids && x.features==y.features && x.forecast==y.forecast);
    // При выгрузке модели сравниваем предсказания Python и C++ на одних строках.
    ifstream probe("work/model_recs.probe");
    if(probe){
        auto model=load_model("work/model_recs");
        int checked=0;
        double expected;
        while(probe>>expected){
            Features f(61);
            for(auto& x:f) probe>>x;
            assert(probe && abs(predict(model,f)-expected)<1e-9);
            ++checked;
        }
        assert(probe.eof() && checked>0 && checked<=100);
        cout<<checked<<" LightGBM scores OK"<<endl;
    }
    cout<<"Time, leakage, eligibility, ranking, collaborative and personal features OK"<<endl;
}
