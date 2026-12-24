// Isolated microbenchmark only. Record this process's instruction pointers, never another process.
#include <signal.h>
#include <ucontext.h>
#include <sys/time.h>
#include <dlfcn.h>
#include <cstdio>
#include <atomic>
#include <cstdint>
static std::atomic<unsigned> count{0};
static_assert(std::atomic<unsigned>::is_always_lock_free);
static uintptr_t samples[8192];
static void record_pc(int, siginfo_t*, void *u) {
 unsigned i=count.fetch_add(1,std::memory_order_relaxed);
 if(i<8192)samples[i]=((ucontext_t*)u)->uc_mcontext.gregs[REG_RIP];
}
extern "C" int begin_profile(){
 struct sigaction a={};a.sa_sigaction=record_pc;a.sa_flags=SA_SIGINFO|SA_RESTART;
 if(sigaction(SIGPROF,&a,nullptr))return -1;
 count=0;itimerval tm={{0,1000},{0,1000}};
 return setitimer(ITIMER_PROF,&tm,nullptr);
}
extern "C" int finish_profile(const char *name){
 itimerval tm={};setitimer(ITIMER_PROF,&tm,nullptr);
 FILE *f=fopen(name,"w");if(!f)return -1;
 for(unsigned i=0;i<count && i<8192;i++){
   Dl_info d={};
   if(dladdr((void*)samples[i],&d))
    fprintf(f,"%s %lx %s\n",d.dli_fname,samples[i]-(uintptr_t)d.dli_fbase,d.dli_sname?d.dli_sname:"?");
 }
 fclose(f);return count;
}

