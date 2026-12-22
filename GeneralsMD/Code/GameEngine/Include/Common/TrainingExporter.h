#pragma once
#include <string>

class AsciiString;
class Object;
class AIGroup;
class GameMessage;

// Configuration is separate from simulation GlobalData: it must not enter game CRCs.
void TrainingExporterConfigure(const char *directory);
void TrainingExporterSetInterval(Int milliseconds);
void TrainingExporterSetPlacementMode(Bool fullMask);
void TrainingExporterSetBinaryFormat(Bool binary);
void TrainingExporterSetScheduledQuietCapture(Bool scheduled);
void TrainingExporterSetAllPlayers(Bool all);
// -trainingPlayers 0,1: the lobby slots whose players are exported (default: every player). FALSE if malformed.
Bool TrainingExporterSetPlayers(const char *slots);
// -trainingGroundCache DIR: where each map's ground-distance table is cached (computed once per map; the map record
// names it). FALSE for an empty directory.
Bool TrainingExporterSetGroundCache(const char *directory);
void TrainingExporterBuildResult(const GameMessage *message, const Object *building);
Bool TrainingExporterIsEnabled();
Bool TrainingExporterBegin(const AsciiString &replay);
void TrainingExporterCapturePreCommands();
Bool TrainingExporterFinish(Bool playbackSucceeded, Bool crcMismatch);
// Live export (self-play): the playback export of the replay this game records, written as the game runs.
// criticSnapshots: the critic's export (every player, 10 s) instead of the training rows; both may run at once.
Bool TrainingExporterBeginLive(const std::string &replay, const std::string &destination, Bool criticSnapshots,
                               Int criticIntervalMilliseconds = 10000);
// completed: the game reached its end (terminated or truncated); otherwise the export is marked .failed.
// No-op (FALSE) without a live export.
Bool TrainingExporterFinishLive(Bool completed);
// -replayServer: export one replay per stdin line in this process, keeping the
// loaded game data. Each process serves one INI package (-mod is fixed at startup).
void TrainingExporterServerConfigure();
Bool TrainingExporterServerEnabled();
Int TrainingExporterServe();
// Optional performance counters, outside exported observations and game state.
enum TrainingPlacementProfilePart { TP_OVERLAP, TP_PATH, TP_TERRAIN };
Bool TrainingExportProfilingEnabled();
void TrainingExportProfilePlacement(TrainingPlacementProfilePart part, double seconds);
// training_commands::objectCommands: menu buttons (including object-target
// scans), object-target scans alone, and the enter/repair/depot target pools.
enum TrainingCommandsProfilePart { TC_BUTTONS, TC_OBJECT_TARGETS, TC_TARGETS };
void TrainingExportProfileCommands(TrainingCommandsProfilePart part, double seconds);

// The same encoder serves replay demonstrations and live self-play policies.
void TrainingObservationReset();
// Call before a live object's death/destroy transition changes visibility.
void TrainingObserveObjectRemoval(const Object *object);
// Observer-only command context, outside simulation state and CRCs.
void TrainingObserveCommand(const GameMessage *message, const AIGroup *selection);
void TrainingObserveValidation(Int playerIndex, const std::string &feedback);
// Observer-only record of a special power's launch sounds (SpecialPowerModule::aboutToDoSpecialPower),
// for the audio cues each player hears. Never affects simulation state.
class SpecialPowerTemplate;
void TrainingObserveSpecialPower(const Object *source, const SpecialPowerTemplate *power, const Coord3D *target);
std::string TrainingObservationJSON(Int playerIndex);
// The same observation as GOBS1 bytes of the episode's stream (scripts/binary_replay.py LiveObservationStream).
std::string TrainingObservationBinary(Int playerIndex);
// For the parity check: the JSON observation, leaving the look's template_stats delta to the binary one.
std::string TrainingObservationJSONCheck(Int playerIndex);
std::string TrainingMapJSON();
std::string TrainingTemplateCatalogJSON();
Bool TrainingHasAttackMoveCommand(Object *object);
Bool TrainingCanAttack(Object *object);
// Explicit viewer, never the local/observer player; shared by all policy APIs.
Bool TrainingObjectVisibleTo(const Object *object, Int playerIndex);
Bool TrainingCanDock(Object *actor, Object *target);
Bool TrainingCanResumeConstruction(Object *actor, Object *target);
std::string TrainingObservationPolicyJSON();
// Read-only, player-information-safe placement preview, at exact grid centres.
std::string TrainingBuildPlacementJSON(Int playerIndex, unsigned builder, const std::string &what,
                                     Int angleIndex, Int bins);
