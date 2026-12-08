# NoteFall frontend

Required Notice: Copyright (c) 2026 ekkx

The React/Three.js application, original assets, scoring rules, score HUD, results dialog and classroom chart files were copied from the team's `piano_rgbd/frontend` at `f8d670fe54a1d18c7ecb4233f1e38643a6ae73ae`. The team's MIDI version is [yolanda880/aie3001-project](https://github.com/yolanda880/aie3001-project/tree/2ab15cec73baf41a9fde6dd5a13249150c59d332). The original [license and notices](LICENSE.md) apply to the reused work.

This edition connects the existing gameplay to the independent depth-displacement backend on loopback port 8774, acknowledges input processed by the browser, sends the selected chart's title with its animation progress, and offers the two bundled white-key charts from the game screen. The built-in MIDI files supply chart notes and timing. Live player input arrives from the depth bridge.

The independent studio was checked against the local `aie3001-project` source at the revision above. All its tracked application sources, public assets, project utilities, example projects and tests are present in this frontend. The native recorder, recording library, editable timeline, save/open project format and exporters share the original audio engine. This edition adds camera input during free play, passes capture timestamps to the native recorder and retains the team's game input during scored performances.

Piano samples are Salamander Grand Piano V3 (close mics), recorded by Alexander Holm, used under [Creative Commons Attribution 3.0](https://creativecommons.org/licenses/by/3.0/). The local installer copies the 480 OGG samples from the original NoteFall sample service. The application uses the original 16 velocity-layer mapping. [Original sample collection](https://archive.org/details/SalamanderGrandPianoV3)
