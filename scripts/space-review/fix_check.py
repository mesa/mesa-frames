"""Do small fixes make main match the reference? Monkeypatches the hexagon table, the torus de-duplication and centre handling."""
import polars as pl, runpy, sys
from mesa_frames import Grid
orig=Grid._compute_offsets
def offs(self,nt):
    df=orig(self,nt)
    if nt=="hexagonal":
        n=[(0,-1),(-1,0),(-1,1),(0,1),(1,0),(1,-1)]
        self._in_between_offsets=self._in_between_offsets.with_columns(in_between_dim_0=pl.Series([a for a,_ in n]),in_between_dim_1=pl.Series([b for _,b in n]))
    return df
Grid._compute_offsets=offs
dd=Grid._df_drop_duplicates
def dedup(self,df,subset=None,keep="first"):
    if subset==self._pos_col_names and "radius" in df.columns:
        subset=self._pos_col_names+self._center_col_names
        df=df.filter(pl.any_horizontal([pl.col(p)!=pl.col(c) for p,c in zip(self._pos_col_names,self._center_col_names)]))
    return dd(self,df,subset,keep)
Grid._df_drop_duplicates=dedup
sys.argv=["reference_check.py","600"]; runpy.run_path("reference_check.py",run_name="__main__")
