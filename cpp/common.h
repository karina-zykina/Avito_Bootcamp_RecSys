#pragma once
#include <bits/stdc++.h>
using namespace std;
using Time = long long;
using Key = uint64_t;
constexpr Time H=3600000000LL, DAY=24*H;
constexpr int NA=INT_MIN;
bool target_time(Time t,Time T){return t>T && t<=T+DAY;}
struct Meta {
    int m,r,l;
    Key group() const {return (Key(unsigned(m))<<32) | unsigned(r);}
    int shard() const {return (unsigned(m)*31+unsigned(r))&127;}
};
Key pairkey(int a,int b){return Key(unsigned(a))<<32 | unsigned(b);}
struct Item {int id; Meta g;};
struct Event {Time t; int u,i; Meta g; int k;};
struct Query {Time t; int u,i;};
struct Request {Query q; Meta g; int idx;};
static_assert(sizeof(Event)==32 && sizeof(Item)==16 && sizeof(Query)==16);
template<class T> vector<T> readbin(string name){
    ifstream in("work/"+name+".bin",ios::binary|ios::ate);
    if(!in || in.tellg()%sizeof(T)) throw runtime_error(name);
    vector<T> x(size_t(in.tellg())/sizeof(T));
    in.seekg(0);
    if(!in.read((char*)x.data(),x.size()*sizeof(T))) throw runtime_error(name);
    return x;
}
template<class T> void savebin(string name,const vector<T>& x){
    ofstream out("work/"+name+".bin",ios::binary);
    if(!out.write((char*)x.data(),x.size()*sizeof(T))) throw runtime_error(name);
}
