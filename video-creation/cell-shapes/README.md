# The shapes of the 302 nerve cells

`cells.txt` lists the 302 names, in the order the recordings use. The videos read `neurons3d.npz`, which you can build from OpenWorm's files:

```
mkdir nml
while read n; do curl -L -o nml/$n.nml https://raw.githubusercontent.com/openworm/CElegansNeuroML/master/CElegans/generatedNeuroML2/$n.cell.nml; done < cells.txt
python3 ../code/cell_shapes.py nml cells.txt neurons3d.npz
```

It gives 302 cells and 13,869 straight pieces.

`added-connections.json` lists the 42 connections that were added by hand, as pairs of cell groups, from the table in the worm's own code. Long video 3 draws them as dashed lines.
