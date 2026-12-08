import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"]="serif"
nfe=[1,2,4,7,10,25,50,100]
ddpm=[317.827,316.547,201.754,96.520,79.327,53.579,45.370,41.242]
ddim=[317.827,316.919,137.340,78.063,62.587,50.537,46.448,44.414]
flow=[357.372,217.756,249.512,57.271,49.646,44.345,43.753,42.106]
sn=[4,7,10,100]
std={"ddpm":[0.179,0.432,1.040,0.182],"ddim":[0.370,0.459,0.471,0.131],"flow":[0.259,0.586,0.427,0.204]}
val={"ddpm":[201.754,96.520,79.327,41.242],"ddim":[137.340,78.063,62.587,44.414],"flow":[249.512,57.271,49.646,42.106]}
fig,ax=plt.subplots(figsize=(6.3,3.0))
for name,y,c,m,l in (("ddpm",ddpm,"#d95f02","o","DDPM (ancestral)"),("ddim",ddim,"#1b9e77","s","DDIM (eta=0)"),("flow",flow,"#7570b3","^","Flow matching (default solver)")):
    ax.plot(nfe,y,marker=m,color=c,label=l,lw=1.4,ms=4.5)
    ax.errorbar(sn,val[name],yerr=std[name],fmt="none",ecolor=c,capsize=3,lw=1)
ax.axhline(7.83,ls="--",c="gray",lw=1,label="Real-vs-real floor (7.83)")
ax.set_xscale("log");ax.set_yscale("log")
ax.set_xlabel("Network evaluations per image (NFE)");ax.set_ylabel("FID (5,000 images)")
ax.grid(alpha=.3);ax.legend(fontsize=7.5)
plt.tight_layout();plt.savefig("fig_fid.png",dpi=220);plt.close()

steps=[10,20,30,40,50]
d10=[94.096,115.467,82.287,118.194,79.327]; d100=[86.048,64.325,45.972,60.839,41.242]
f10=[53.36,55.02,54.159,50.092,49.646]; f100=[49.36,49.331,47.945,37.802,42.106]
fig,axs=plt.subplots(1,2,figsize=(6.5,2.7),sharey=True)
for ax,(d,f,t) in zip(axs,((d10,f10,"10 NFE"),(d100,f100,"100 NFE"))):
    ax.plot(steps,d,"o-",c="#d95f02",label="DDPM");ax.plot(steps,f,"^-",c="#7570b3",label="Flow matching")
    ax.set_title(t,fontsize=9);ax.set_xlabel("Training steps (thousands)");ax.grid(alpha=.3)
axs[0].set_ylabel("FID (5,000 images)");axs[0].legend(fontsize=8)
plt.tight_layout();plt.savefig("fig_ckpt.png",dpi=220);plt.close()
