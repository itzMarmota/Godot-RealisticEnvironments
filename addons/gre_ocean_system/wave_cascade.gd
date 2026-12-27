@tool
class_name GREWaveCascade extends Resource
## One FFT tile of GREOceanSystem.spectrum's waves. Several cascades with different tile
## lengths combine long swell, mid waves and small surface detail: they split the
## spectrum by wavelength, each drawing waves up to tile_length / 6 and leaving the
## longer ones to the next larger tile (GREOceanSystem keeps the bands).
##
## A cascade holds only settings; GREOceanSystem keeps the simulation state, so one
## cascade resource can be shared by several oceans.

## Repeating world-space size of this tile in meters. Larger tiles hold broad swell
## and long waves; smaller ones local chop and surface detail. Pick lengths that don't
## divide each other, so the tiles never repeat in step. Changing it regenerates the
## spectra at once (no crossfade).
@export_range(1.0, 2000.0, 0.1, "or_greater", "suffix:m") var tile_length := 50.0 :
	set(value):
		tile_length = maxf(value, 0.01)
		emit_changed()
