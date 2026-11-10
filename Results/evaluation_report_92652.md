# Multimodal Flood SLM - Downstream Evaluation Report

| Scenario | Severity Acc | Fact Acc | Hallucination Rate | Peak Q Bin Acc | Area Bin Acc | Mean Confidence | Low-Confidence Rate |
|---|---|---|---|---|---|---|---|
| **both** | 90.0% | 85.0% | 12.8% | 70.0% | 80.0% | 0.979 | 0.0% |
| **image_only** | 90.0% | 87.5% | 12.5% | 60.0% | 100.0% | 0.977 | 0.0% |
| **hydro_only** | 80.0% | 75.0% | 23.1% | 60.0% | 60.0% | 0.970 | 0.0% |

## Sample Predictions & Fallbacks

### Scenario: both
- **Sample ID**: `year10_plan1`
- **Ground Truth**: `{'peak_q': 1123.6, 'flooded_pct': 5.37, 'dominant_class': 'class3', 'severity': 'high', 'peak_q_bin': 'moderate', 'area_bin': 'moderate'}`
- **Predicted Facts**: `{'severity': 'high', 'peak_q_bin': 'moderate', 'area_bin': 'moderate', 'dominant_depth': 'deep'}`
- **Confidence**: `0.982`
- **Generated**: this is a high flood event . the peak river discharge is moderate . inundation extent across the basin is moderate . the dominant water depth across flooded zones is deep ( 1 . 0 – 2 . 0 m ) . widespread deep inundation requires targeted emergency flood response

### Scenario: image_only
- **Sample ID**: `year10_plan1`
- **Ground Truth**: `{'peak_q': 1123.6, 'flooded_pct': 5.37, 'dominant_class': 'class3', 'severity': 'high', 'peak_q_bin': 'moderate', 'area_bin': 'moderate'}`
- **Predicted Facts**: `{'severity': 'high', 'peak_q_bin': 'moderate', 'area_bin': 'moderate', 'dominant_depth': 'deep'}`
- **Confidence**: `0.979`
- **Generated**: this is a high flood event . the peak river discharge is moderate . inundation extent across the basin is moderate . the dominant water depth across flooded zones is deep ( 1 . 0 – 2 . 0 m ) . widespread deep inundation requires targeted emergency flood response

### Scenario: hydro_only
- **Sample ID**: `year10_plan1`
- **Ground Truth**: `{'peak_q': 1123.6, 'flooded_pct': 5.37, 'dominant_class': 'class3', 'severity': 'high', 'peak_q_bin': 'moderate', 'area_bin': 'moderate'}`
- **Predicted Facts**: `{'severity': 'high', 'peak_q_bin': 'moderate', 'area_bin': 'minimal', 'dominant_depth': 'deep'}`
- **Confidence**: `0.970`
- **Generated**: this is a high flood event . the peak river discharge is moderate . inundation extent across the basin is minimal . the dominant water depth across flooded zones is deep ( 1 . 0 – 2 . 0 m ) . widespread deep inundation requires targeted emergency flood response

