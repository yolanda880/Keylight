# Sources and scope

The playable desktop game reuses the team's React/Three.js frontend, classroom charts, rhythm scoring, combo counter and results dialog. [Frontend revisions, author notice and license](frontend/SOURCE.md). The loopback clock, event, timeline and result protocol was adapted from `piano_rgbd/backend/calibration/bridge.py`. The live depth adapter, camera handoff, standalone launcher, web server, browser acknowledgements and camera-to-game tests were implemented for this checkout. The scripted timing fixture derives from the team's classroom browser test.

The independent backup project supplied the Astra Pro adapter, the Windows OpenNI runtime, the measured colour intrinsics and the WinMM input example. Source paths, authorship, binary versions and hashes are listed in [SOURCES_ACQUISITION.md](SOURCES_ACQUISITION.md). Running this checkout requires no sibling source tree.

Google supplies the pretrained MediaPipe Hand Landmarker. The model, license, versioned download and checksum are included in [the model source record](mlpiano/assets/hand_model_source.md).

The current KOMPLETE keyboard measurement, per-session registration, hand patch filtering, multi-region surface features, local hand/keyboard association, guided acquisition, archive, replay, analysis, rule detector and white-key editor were developed for this experiment. The static geometry fixture is a real lights-off Astra Pro setup exposure taken on November 25. Its non-keyboard rows have been blanked. It contains no press or finger annotations. Data under sessions and outputs/local is retained locally and excluded from Git.

The five-key acquisition study, fast surface rule, temporal finger-assignment experiment, live timing evaluation and forest training/evaluation pipeline were written in this project. The JSON decision trees in `models/` were fitted here with scikit-learn 1.7.2. Their experiment manifests identify the local source recordings, partitions, feature groups and implementation hashes. WinMM note messages supply training/evaluation labels. Only camera observations enter the live detector.
