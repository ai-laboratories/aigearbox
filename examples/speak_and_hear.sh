#!/bin/sh
set -eu
aigearbox speak tts "The engine speaks, and then it listens to itself." -o said.wav
aigearbox hear stt said.wav
