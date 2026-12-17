/* Same two CENC rules as forecast_external/china_cells.py. Separate parent
 * and query arrays allow delayed historical parents with distinct marks.
 * All angular coordinates here are radians. */
#include <math.h>

#define R 6378.1
#define H (M_PI/36000.)
static inline double sq(double x) {return x*x;}
static inline double range2(double hav) {
    return 4*R*R*sq(asin(sqrt(hav)));
}

static double radial(double cp,double d,double rho,int k,const double *x,const double *w) {
    double total=0.;
    for (int side=0;side<2;side++) {
        double edge=R*H*(side?cp:1.);
        double lim=atan(side?1./cp:cp);
        for (int j=0;j<k;j++) {
            double rr=sq(edge/cos(.5*(x[16*k+j]+1.)*lim));
            total+=w[16*k+j]*lim*(-expm1(-rho*log1p(rr/d)));
        }
    }
    return total*pow(d,-rho)/rho;
}

static double cell(double lat,double dl,double a,double ca,double d,double rho,
                   int k,const double *x,const double *w) {
    double total=0., east[11];
    for (int j=0;j<k;j++) east[j]=sq(sin(.5*(dl+H*x[16*k+j])));
    for (int i=0;i<k;i++) {
        double p=lat+H*x[16*k+i], cp=cos(p);
        double north=sq(sin(.5*(p-a))), row=0.;
        for (int j=0;j<k;j++) {
            double rr=range2(north+cp*ca*east[j]);
            row+=w[16*k+j]*pow(rr+d,-1.-rho);
        }
        total+=w[16*k+i]*cp*row;
    }
    return total*sq(R*H);
}

void integrate(int nq,int ns,const double *t,const double *la,const double *lo,
               const double *st,const double *a,const double *b,const double *ca,
               const double *A,const double *D,double c,double omega,double tau,
               double rho,const double *x,const double *w,double *low,double *high) {
    #pragma omp parallel for schedule(dynamic,4)
    for(int i=0;i<nq;i++){
        double cp=cos(la[i]),area=4*R*R*H*sin(H)*cp;
        double far=0.,l=0.,h=0.;
        for(int j=0;j<ns && st[j]<t[i];j++){
            double dt=t[i]-st[j], dl=lo[i]-b[j];
            double time=A[j]*exp(-dt/tau-(1.+omega)*log(dt+c));
            double rr=range2(sq(sin(.5*(la[i]-a[j])))+cp*ca[j]*sq(sin(.5*dl)));
            if (rr>=1600.) {
                far+=time*pow(rr+D[j],-1.-rho);
            } else if(rr<1e-8) {
                l+=time*radial(cp,D[j],rho,10,x,w);
                h+=time*radial(cp,D[j],rho,16,x,w);
            } else {
                int k=rr<4?7:rr<25?4:rr<400?2:1;
                int m=rr<4?11:rr<25?6:rr<400?3:2;
                l+=time*cell(la[i],dl,a[j],ca[j],D[j],rho,k,x,w);
                h+=time*cell(la[i],dl,a[j],ca[j],D[j],rho,m,x,w);
            }
        }
        low[i]=l+area*far;
        high[i]=h+area*far;
    }
}
