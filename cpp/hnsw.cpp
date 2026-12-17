#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <random>
#include <utility>
#include <vector>

namespace py=pybind11;
using Pair=std::pair<float,int>;
using MaxHeap=std::priority_queue<Pair>;
using MinHeap=std::priority_queue<Pair,std::vector<Pair>,std::greater<Pair>>;

class HNSW
{

public:

    int dim,M,M0,efc;
    int n=0,top=-1,entry=-1;
    double ml;
    long long ndist=0;
    std::mt19937_64 rng;
    std::vector<float> data;
    std::vector<int> level,label;
    std::vector<std::vector<std::vector<int>>> links;
    std::vector<char> tomb,gone;
    std::vector<unsigned> seen;
    unsigned tag=0;

    HNSW(int dim,int M,int efc,unsigned long long seed)
    {
        this->dim=dim;
        this->M=M;
        this->efc=efc;
        M0=2*M;
        ml=1.0/std::log((double)M);
        rng.seed(seed);
    }

    float dist(const float *a,const float *b)
    {
        ndist++;
        float s=0;
        for(int i=0;i<dim;++i)
        {
            float d=a[i]-b[i];
            s+=d*d;
        }
        return s;
    }

    const float *vec(int i)
    {
        return data.data()+(size_t)i*dim;
    }

    void next_tag()
    {
        tag++;
        if(tag==0)
        {
            std::fill(seen.begin(),seen.end(),0);
            tag=1;
        }
    }

    int greedy(const float *q,int ep,int layer)
    {
        float best=dist(q,vec(ep));
        bool moved=1;
        while(moved)
        {
            moved=0;
            for(int nb:links[ep][layer])
            {
                float d=dist(q,vec(nb));
                if(d<best)
                {
                    best=d;
                    ep=nb;
                    moved=1;
                }
            }
        }
        return ep;
    }

    MaxHeap layer_search(const float *q,int ep,int ef,int layer,int want)
    {
        next_tag();
        MinHeap cand;
        MaxHeap res;
        float d0=dist(q,vec(ep));
        seen[ep]=tag;
        cand.push({d0,ep});
        if(ok(ep,want))
        {
            res.push({d0,ep});
        }
        float bound=res.empty()?std::numeric_limits<float>::max():d0;
        while(!cand.empty())
        {
            Pair c=cand.top();
            if(c.first>bound&&(int)res.size()>=ef)
            {
                break;
            }
            cand.pop();
            for(int nb:links[c.second][layer])
            {
                if(seen[nb]==tag)
                {
                    continue;
                }
                seen[nb]=tag;
                float d=dist(q,vec(nb));
                if((int)res.size()<ef||d<bound)
                {
                    cand.push({d,nb});
                    if(ok(nb,want))
                    {
                        res.push({d,nb});
                        if((int)res.size()>ef)
                        {
                            res.pop();
                        }
                        bound=res.top().first;
                    }
                }
            }
        }
        return res;
    }

    bool ok(int i,int want)
    {
        if(tomb[i])
        {
            return 0;
        }
        return want<0||label[i]==want;
    }

    std::vector<int> select(int base,std::vector<Pair> cands,int m)
    {
        std::sort(cands.begin(),cands.end());
        std::vector<int> out;
        for(auto &c:cands)
        {
            if((int)out.size()>=m)
            {
                break;
            }
            bool keep=1;
            for(int r:out)
            {
                if(dist(vec(c.second),vec(r))<c.first)
                {
                    keep=0;
                    break;
                }
            }
            if(keep)
            {
                out.push_back(c.second);
            }
        }
        return out;
    }

    void shrink(int node,int layer)
    {
        int cap=layer==0?M0:M;
        auto &lst=links[node][layer];
        if((int)lst.size()<=cap)
        {
            return;
        }
        std::vector<Pair> c;
        for(int nb:lst)
        {
            c.push_back({dist(vec(node),vec(nb)),nb});
        }
        lst=select(node,c,cap);
    }

    void insert_one(const float *x)
    {
        int id=n++;
        data.insert(data.end(),x,x+dim);
        std::uniform_real_distribution<double> u(0.0,1.0);
        int l=(int)std::floor(-std::log(1.0-u(rng))*ml);
        level.push_back(l);
        label.push_back(0);
        tomb.push_back(0);
        gone.push_back(0);
        seen.push_back(0);
        links.emplace_back(l+1);
        if(entry<0)
        {
            entry=id;
            top=l;
            return;
        }
        int ep=entry;
        for(int layer=top;layer>l;--layer)
        {
            ep=greedy(vec(id),ep,layer);
        }
        for(int layer=std::min(l,top);layer>=0;--layer)
        {
            MaxHeap res=layer_search(vec(id),ep,efc,layer,-1);
            std::vector<Pair> c;
            while(!res.empty())
            {
                c.push_back(res.top());
                res.pop();
            }
            if(c.empty())
            {
                continue;
            }
            std::vector<int> nbs=select(id,c,M);
            links[id][layer]=nbs;
            for(int nb:nbs)
            {
                links[nb][layer].push_back(id);
                shrink(nb,layer);
            }
            ep=c.back().second;
        }
        if(l>top)
        {
            top=l;
            entry=id;
        }
    }

    void add(py::array_t<float,py::array::c_style|py::array::forcecast> x)
    {
        auto b=x.unchecked<2>();
        for(py::ssize_t i=0;i<b.shape(0);++i)
        {
            insert_one(b.data(i,0));
        }
    }

    std::pair<py::array_t<long long>,py::array_t<float>> run(py::array_t<float,py::array::c_style|py::array::forcecast> qs,int k,int ef,std::vector<int> wants)
    {
        auto q=qs.unchecked<2>();
        py::ssize_t nq=q.shape(0);
        py::array_t<long long> ids({nq,(py::ssize_t)k});
        py::array_t<float> ds({nq,(py::ssize_t)k});
        auto I=ids.mutable_unchecked<2>();
        auto D=ds.mutable_unchecked<2>();
        for(py::ssize_t i=0;i<nq;++i)
        {
            const float *v=q.data(i,0);
            int ep=entry;
            for(int layer=top;layer>0;--layer)
            {
                ep=greedy(v,ep,layer);
            }
            MaxHeap res=layer_search(v,ep,std::max(ef,k),0,wants[i]);
            while((int)res.size()>k)
            {
                res.pop();
            }
            int m=(int)res.size();
            for(int j=k-1;j>=0;--j)
            {
                if(j>=m)
                {
                    I(i,j)=-1;
                    D(i,j)=std::numeric_limits<float>::max();
                }
                else
                {
                    I(i,j)=res.top().second;
                    D(i,j)=res.top().first;
                    res.pop();
                }
            }
        }
        return {ids,ds};
    }

    std::pair<py::array_t<long long>,py::array_t<float>> search(py::array_t<float,py::array::c_style|py::array::forcecast> qs,int k,int ef)
    {
        std::vector<int> wants(qs.shape(0),-1);
        return run(qs,k,ef,wants);
    }

    std::pair<py::array_t<long long>,py::array_t<float>> search_label(py::array_t<float,py::array::c_style|py::array::forcecast> qs,int k,int ef,std::vector<int> wants)
    {
        return run(qs,k,ef,wants);
    }

    void set_labels(std::vector<int> labels)
    {
        label=labels;
    }

    void mark_deleted(std::vector<int> ids)
    {
        for(int i:ids)
        {
            tomb[i]=1;
        }
    }

    void remove(std::vector<int> ids)
    {
        for(int i:ids)
        {
            gone[i]=1;
            tomb[i]=1;
        }
        for(int i=0;i<n;++i)
        {
            if(gone[i])
            {
                for(auto &lst:links[i])
                {
                    lst.clear();
                }
                continue;
            }
            for(auto &lst:links[i])
            {
                std::vector<int> keep;
                for(int nb:lst)
                {
                    if(!gone[nb])
                    {
                        keep.push_back(nb);
                    }
                }
                lst=keep;
            }
        }
        if(gone[entry])
        {
            entry=-1;
            top=-1;
            for(int i=0;i<n;++i)
            {
                if(!gone[i]&&level[i]>top)
                {
                    top=level[i];
                    entry=i;
                }
            }
        }
    }

    std::vector<int> neighbors(int i,int layer)
    {
        return links[i][layer];
    }
};

PYBIND11_MODULE(_hnsw,m)
{
    py::class_<HNSW>(m,"HNSW")
        .def(py::init<int,int,int,unsigned long long>(),py::arg("dim"),py::arg("M")=16,py::arg("ef_construction")=200,py::arg("seed")=0)
        .def("add",&HNSW::add)
        .def("search",&HNSW::search,py::arg("queries"),py::arg("k"),py::arg("ef"))
        .def("search_label",&HNSW::search_label)
        .def("set_labels",&HNSW::set_labels)
        .def("mark_deleted",&HNSW::mark_deleted)
        .def("remove",&HNSW::remove)
        .def("neighbors",&HNSW::neighbors)
        .def_readonly("n",&HNSW::n)
        .def_readonly("top",&HNSW::top)
        .def_readwrite("ndist",&HNSW::ndist);
}
