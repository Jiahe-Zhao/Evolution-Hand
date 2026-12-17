#include <mujoco/mujoco.h>
#include <math.h>
static double dist(const double*a,const double*b){
 double x=a[0]-b[0],y=a[1]-b[1],z=a[2]-b[2];return sqrt(x*x+y*y+z*z);
}
int run(const mjModel*m,mjData*d,int test,double mg,double D,const double*p){
 double *w=d->xfrc_applied+6*(m->nbody-1),q[3]={0},*pos=d->qpos+m->nq-7;
 int touch=0,idx[]={0,2,2,0,0,1,1,5,5};
 for(int i=0;i<500;i++){
  if(test==1||test==2)w[2]=-test*.5*mg*fmin(1.,(i+1)*.01);
  if(test>2)w[idx[test]]=(i<80)*(test%2?.5:-.5)*mg*(test>=7?D/2000.:1.);
  mj_step(m,d);
  if(dist(pos,p)>.010)return 0;
  if(i==399)for(int j=0;j<3;j++)q[j]=pos[j];
  if(i>=400&&dist(pos,q)>.001)return 0;
  double fsum=0;
  for(int k=0;k<d->ncon;k++){
   mjContact*c=d->contact+k;
   if(c->dist<-.0008)return 0;
   if(i>=400&&c->dist<0&&(c->geom[0]==m->ngeom-1||c->geom[1]==m->ngeom-1)){
    double f[6];mj_contactForce(m,d,k,f);if(f[0]>=1e-6)fsum+=f[0];
   }
  }
  touch+=fsum>.01;
 }
 return touch>=90;
}
