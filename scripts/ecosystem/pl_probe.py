import polars as pl, numpy as np, time, sys, sysconfig
print(sys.version.split()[0], pl.__version__, "Py_GIL_DISABLED:", sysconfig.get_config_var("Py_GIL_DISABLED"), "threads", pl.thread_pool_size())
for n in (10**4,10**6,10**7):
    df=pl.DataFrame({"w":np.ones(n,np.int64)}); s=df["w"]; a=np.ones(n,np.int64)
    def t(f,k=20):
        x=time.perf_counter()
        for i in range(k): f()
        return (time.perf_counter()-x)/k*1e6
    print(f"n={n:>8}: write 1 value  pl.Series.scatter {t(lambda: s.clone().scatter(5,2)):10.1f} us | when/then {t(lambda: df.with_columns(pl.when(pl.int_range(pl.len())==5).then(2).otherwise('w').alias('w'))):10.1f} us | numpy a[5]=2 {t(lambda: a.__setitem__(5,2)):6.2f} us")
    s=None; df2=pl.DataFrame({"w":np.ones(n,np.int64)})
    def inplace():
        col=df2.to_series(0); col[5]=2
    print(f"             Series[i]=v on a column {t(inplace):10.1f} us")
