// Cyclic coordinate descent with active sweeps for batched, independent Lasso.
// Objective: 0.5 ||x - a D||^2 + penalty * ||a||_1, G=D D^T, C=X D^T.
// C and G are inputs. A is a warm start and receives the solution.
// A full sweep checks the KKT conditions for all coordinates.
#include <vector>
#include <algorithm>
#include <cmath>
extern "C" void encode(int n, int k, const double* G, const double* C, double* A,
                       double penalty, double tolerance, int sweeps) {
  std::vector<double> r(k);
  for(int i=0; i<n; ++i){
    double* a=A+i*k;
    std::copy(C+i*k,C+(i+1)*k,r.begin());
    auto update = [&](int j,double delta) {
      const double* row=G+j*k;
      for(int l=0;l<k;++l) r[l]-=delta*row[l];
    };
    for(int j=0;j<k;++j)if(a[j]!=0.) update(j,a[j]);
    bool full=true;
    for(int t=0;t<sweeps;++t){
      double change=0.;
      for(int j=0;j<k;++j){
        if(!full && a[j]==0.)continue;
        double dj=G[j*k+j]; if(dj<1.e-12)continue;
        const double z=r[j]+a[j]*dj;
        double u=z>penalty?(z-penalty)/dj:(z<-penalty?(z+penalty)/dj:0.);
        double diff=u-a[j];
        if(std::abs(diff)>tolerance*.05){
          change=std::max(change,std::abs(diff));
          update(j,diff); a[j]=u;
        }
      }
      if(full && change<tolerance)break;
      full=(change<tolerance || t%4==3);
    }
  }
}
