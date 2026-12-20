#pragma once
#include "collaborative.h"

// Один проход по истории покупателя в паре (микрокатегория, регион).
// События упорядочены по времени. Снимок группы и контакты уже ограничены T.
struct PersonalRecs {
    struct Trail {
        Time view=LLONG_MIN, fav=LLONG_MIN, gap=0;
        int session=0, after_fav=0;
        float weight=0, proximity=0;
    };
    const Group& group;
    unordered_map<int,Trail> trail;
    unordered_map<int,array<float,3>> profile;
    array<float,3> total{};
    float views=0;
    int anchor_session=0;

    PersonalRecs(Pool& p,span<const Event> hist):group(p.g){
        Time prev=LLONG_MIN;
        int session=0;
        // Локация получает не более одного голоса на товар и тип действия.
        // Повторы просмотров сохраняем отдельно для последовательной модели.
        unordered_set<int> contacted;
        auto vote=[&](int loc,int kind,float weight){
            if(loc==NA) return;
            profile[loc][kind]+=weight;
            total[kind]+=weight;
        };
        for(const auto& e:hist){
            if(e.t>p.T) break;
            if(prev==LLONG_MIN || e.t-prev>H/2) ++session;
            prev=e.t;
            if(e.t==p.q.q.t && e.i==p.q.q.i && !e.k) anchor_session=session;
            if(e.k==2){
                if(p.policy.blocked.count(e.i) && contacted.insert(e.i).second)
                    vote(e.g.l,2,exp2f(-hours(p.T,e.t)/168));
                continue;
            }
            auto& x=trail[e.i];
            if(e.k==1){
                x.fav=e.t;
                continue;
            }
            if(x.view!=LLONG_MIN) x.gap=e.t-x.view;
            if(x.fav!=LLONG_MIN && x.fav<e.t) ++x.after_fav;
            x.view=e.t;
            float w=exp2f(-hours(p.T,e.t)/24);
            x.weight+=w;
            views+=w;
            // Близость к якорю считаем в его сессии даже при наличии
            // последующих действий между просмотром и моментом выдачи.
            if(e.t<=p.q.q.t){
                x.session=session;
                x.proximity=exp2f(-hours(p.q.q.t,e.t)*6);
            }
        }
        for(const auto& [id,x]:trail){
            auto it=group.pos.find(id);
            if(it==group.pos.end()) continue;
            int loc=group.items[it->second].loc;
            if(x.view!=LLONG_MIN) vote(loc,0,exp2f(-hours(p.T,x.view)/24));
            if(x.fav!=LLONG_MIN) vote(loc,1,exp2f(-hours(p.T,x.fav)/72));
        }
    }

    array<float,4> geo(int j) const {
        int loc=group.items[j].loc;
        auto it=profile.find(loc);
        if(it==profile.end()) return {};
        auto& v=it->second;
        auto found=group.local.find(loc);
        float background=found==group.local.end()?0.f:
            float(found->second.size())/float(group.items.size());
        // Сглаживание ограничивает вклад единичного действия в редкой локации.
        float share=(v[0]+3*v[1]+6*v[2])/(1+total[0]+3*total[1]+6*total[2]);
        return {v[0]/(1+total[0]),v[1]/(1+total[1]),v[2]/(1+total[2]),
                share/sqrtf(.001f+background)};
    }

    array<float,4> repeat(int j) const {
        auto it=trail.find(group.items[j].id);
        if(it==trail.end()) return {0,0,-1,0};
        auto& x=it->second;
        return {x.weight/(1+views),
                anchor_session && x.session==anchor_session ? x.proximity : 0.f,
                x.gap>0 ? log1pf(float(x.gap)/H) : -1.f,
                float(x.after_fav)};
    }
};

Features rec_features(Pool& p,Row row,int rank,const Collaborative& cf,const PersonalRecs& personal){
    auto f=p.features(row,rank);
    auto it=cf.votes.find(row.j);
    Evidence x=it==cf.votes.end() ? Evidence{} : it->second;
    for(auto a:{x.item,x.user,x.messages,personal.geo(row.j),personal.repeat(row.j)})
        f.insert(f.end(),a.begin(),a.end());
    return f;
}
