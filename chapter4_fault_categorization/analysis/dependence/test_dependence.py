"""Bootstrap and aggregation invariants, independent of the scientific outputs."""
import unittest
import numpy as np
import taxonomy_dependence as taxonomy
import summarize_prediction as prediction


class DependenceTests(unittest.TestCase):
    def test_paired_composition(self):
        cells = np.array([[[2.,0.],[1.,1.]],[[0.,2.],[2.,0.]]])
        np.testing.assert_array_equal(taxonomy.composition(cells),[[.5,-.5],[-1.,1.]])
        # Duplicating the entire first project retains both classes together.
        sampled = np.array([2.,0.]) @ cells.reshape(2,-1)
        np.testing.assert_array_equal(sampled.reshape(2,2),[[4.,0.],[2.,2.]])

    def test_simultaneous_family_covers_fixed_draws(self):
        point = np.full((3,6),.1)
        draws = np.repeat(point[None],100,axis=0)
        result = taxonomy.simultaneous(point,draws)
        np.testing.assert_allclose(result["lower"],point)
        np.testing.assert_allclose(result["upper"],point)

    def test_constant_baselines(self):
        y=np.array([0,0,1,1])
        cells=prediction.confusion_cells(y,np.ones(4))
        np.testing.assert_array_equal(cells,[0.,2.,0.,2.])
        np.testing.assert_allclose(prediction.four(cells),[.5,1.,2/3,0.])

    def test_event_weighting(self):
        y=np.array([0,0,0,1])
        score=np.array([0.,0.,0.,0.])
        cells=prediction.confusion_cells(y,score,np.array([1/3,1/3,1/3,1]))
        np.testing.assert_array_equal(cells,[1.,0.,1.,0.])
        np.testing.assert_array_equal(prediction.four(cells),[.5,0.,0.,1.])


if __name__ == "__main__":
    unittest.main()
