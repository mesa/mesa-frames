"""Apply the review corrections inside the raw patches. Usage: python refold.py STEP (run in src/fixes after applying raw patch STEP)."""
import sys
def edit(p, *subs):
    s = open(p, encoding="utf-8").read()
    for a, b in subs:
        assert s.count(a) == 1, (p, s.count(a), a)
        s = s.replace(a, b)
    open(p, "w", encoding="utf-8", newline="\n").write(s)
A, T = "mesa_frames/concrete/agentset.py", "tests/test_agentset.py"
step = sys.argv[1]
if step == "1":
    s = open(A, encoding="utf-8").read()
    i = s.index("        obj = self._get_obj(inplace)\n        method = getattr(obj, method_name)\n"); j = s.index("    def get(\n", i)
    s = s[:i] + '''        obj = self._get_obj(inplace)
        ids = None if mask is None else obj._get_masked_df(mask).get_column("unique_id", default=None)
        if ids is None or ids.n_unique() == len(obj):
            result = getattr(obj, method_name)(*args, **kwargs)
        else:
            # Run on a part with only these agents. Meanwhile the model still sees them all.
            part = object.__new__(type(obj))
            part.__dict__.update(obj.__dict__)
            b_mask = obj.index.is_in(ids.implode())
            part._df, part._mask = obj._df.filter(b_mask), obj._mask.filter(b_mask)
            result = getattr(part, method_name)(*args, **kwargs)
            obj._merge_part(part, ids)
        return result if return_results else obj

    def _merge_part(self, part: Self, ids: pl.Series) -> None:
        """Replace the agents in ``ids`` by those in ``part``. New agents go at the end."""
        order = self.index
        b_mask = order.is_in(ids.implode())
        others = self._df.filter(~b_mask)
        active = pl.concat(
            [part.index.filter(part._mask), order.filter(~b_mask & self._mask)]
        )
        df = pl.concat([part._df, others], how="diagonal_relaxed")
        self.__dict__.update(part.__dict__)
        self._df = pl.concat(
            [
                order.to_frame().join(
                    df, on="unique_id", how="inner", maintain_order="left"
                ),
                df.filter(~df["unique_id"].is_in(order.implode())),
            ],
            how="diagonal_relaxed",
        )
        self._update_mask(active)

''' + s[j:]
    open(A, "w", encoding="utf-8", newline="\n").write(s)
    edit(T, ("    def fail(self) -> None:\n", '''    def share(self) -> None:
        self["share"] = self["wealth"] * 10 / self.model.sets[0]["wealth"].sum()

    def remove_poorest(self) -> None:
        self.model.sets[0].remove(self.model.sets[0]["wealth"] == 1)

    def fail(self) -> None:
'''), ("    def test_births_and_deaths(self, wealth_agents: WealthAgents):\n", '''    def test_model_still_has_all_agents(self, wealth_agents: WealthAgents):
        wealth_agents.do("share", mask=wealth_agents["wealth"] > 2)
        assert wealth_agents["share"].to_list() == [None, None, 3, 4]
        wealth_agents.do("remove_poorest", mask=wealth_agents["wealth"] > 2)
        assert wealth_agents["wealth"].to_list() == [2, 3, 4]

    def test_births_and_deaths(self, wealth_agents: WealthAgents):
'''))
elif step == "2":
    edit(A, ("mask = (mask & filter_func(obj)).fill_null(False)", "mask = mask & obj._get_bool_mask(filter_func(obj))"))
    edit(T, ("        assert wealth_agents.active_agents[\"wealth\"].to_list() == [2, 3]\n", '''        assert wealth_agents.active_agents["wealth"].to_list() == [2, 3]
        # An expression works too
        wealth_agents.select(filter_func=lambda a: pl.col("age") > 3)
        assert wealth_agents.sort("age").active_agents["wealth"].to_list() == [4, 1]
'''))
elif step == "3":
    edit(A, ('''        # Free their cells too, unless this is a copy of the set in the model
        if obj.model._space is not None and any(s is obj for s in obj.model.sets):
            obj.model.space.remove_agents(ids)
        return obj._discard(ids)
''', '''        obj._free_cells(ids)
        return obj._discard(ids)

    def _free_cells(self, ids: pl.Series) -> None:
        """Take agents off the grid, unless this is a copy of the set in the model."""
        if self.model._space is not None and any(s is self for s in self.model.sets):
            self.model.space.remove_agents(ids)
'''), ('''        self._update_mask(active)

    def get(''', '''        self._update_mask(active)
        self._free_cells(order.filter(~order.is_in(self.index.implode())))

    def get('''))
    edit(T, ('''    @pytest.mark.parametrize("mask", [None, "active"])
    def test_newborns_can_be_placed_right_away(self, agents: WealthAgents, mask):
''', '''    def test_newborns_can_be_placed_right_away(self, agents: WealthAgents):
'''), ('agents.do("birth_and_place", mask=mask)', 'agents.do("birth_and_place")'))
elif step == "4":
    edit("mesa_frames/abstract/space.py", ('''                raise ValueError("Some agents are present in both agents0 and agents1")
''', '''                raise ValueError("Some agents are present in both agents0 and agents1")
            if ids0.n_unique() != len(ids0) or ids1.n_unique() != len(ids1):
                raise ValueError("Some agents are present multiple times")
'''))
    edit("tests/test_grid.py", ('''            Grid(model, [5, 5]).place_agents(ids[[0, 0]], [[1, 1], [2, 2]])
''', '''            Grid(model, [5, 5]).place_agents(ids[[0, 0]], [[1, 1], [2, 2]])
        grid = Grid(model, [5, 5])
        grid.place_agents(ids[:3], [[0, 0], [1, 1], [2, 2]])
        with pytest.raises(ValueError, match="multiple times"):
            grid.swap_agents(ids[[0, 0]], ids[[1, 2]])
'''))
elif step == "6":
    edit("docs/general/user-guide/1_classes.md", ("- Agents that are removed from their set are also removed from the grid\n", "- Agents removed with `remove` or `discard` also leave the grid; assigning a filtered DataFrame to `df` doesn't do that\n"))
    edit("docs/general/tutorials/3_advanced_tutorial.py", ("introduced by synchronous conflict resolution (e.g., a few more retirements when conflicts cluster).", "introduced by synchronous conflict resolution."),
         ("the final-step Gini differs by ≈0.045, and wealth-trait correlations diverge by a few 1e-2 to 1e-1.", "the final-step Gini differs by ≈0.016."))
elif step == "7":
    edit(".github/workflows/release.yml", ('python -c "import', 'python -P -c "import'))
