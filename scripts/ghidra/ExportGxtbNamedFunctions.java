// Headless Ghidra script for focused g-xTB binary recovery.
//
// Example for the ref/g-xtb df43e00 Linux x86-64 binary after import/analyze:
//   docker run --rm --platform linux/amd64 --privileged \
//     --cap-add=SYS_PTRACE \
//     --security-opt seccomp=unconfined \
//     --security-opt apparmor=unconfined \
//     --security-opt label=disable \
//     -v "$PWD:/repo" -w /repo ctb-static-analysis:latest \
//     analyzeHeadless \
//       /repo/target/gxtb-df43e00/analysis/ghidra/project gxtb_df43e00 \
//       -process gxtb \
//       -noanalysis \
//       -scriptPath /repo/scripts/ghidra \
//       -postScript ExportGxtbNamedFunctions.java \
//       /repo/target/gxtb-df43e00/analysis/ghidra/export

import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileOptions;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.decompiler.DecompiledFunction;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.CodeUnit;
import ghidra.program.model.listing.CodeUnitIterator;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolTable;

import java.io.File;
import java.io.FileWriter;
import java.io.PrintWriter;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class ExportGxtbNamedFunctions extends GhidraScript {
    private static final String[] TARGETS = new String[] {
        "rdpar_",
        "rdpar_eeq_",
        "rdtmeeq_",
        "setfock_mat_",
        "setfock_mat4_",
        "setfock_indo_",
        "eeq_bc_",
        "tblite_exchange_fock_mp_get_kgrad_",
        "tblite_exchange_fock_mp_get_kgrad_.a",
        "tblite_exchange_fock_mp_get_kgrad_.V",
        "tblite_exchange_fock_mp_get_kgrad_.A"
    };

    @Override
    protected void run() throws Exception {
        String[] args = getScriptArgs();
        File outDir = args.length > 0 ? new File(args[0]) : new File("gxtb_named_function_export");
        if (!outDir.exists() && !outDir.mkdirs()) {
            throw new RuntimeException("failed to create output directory: " + outDir);
        }

        Map<String, Function> functions = resolveTargets();
        DecompInterface decompiler = new DecompInterface();
        DecompileOptions options = new DecompileOptions();
        options.grabFromProgram(currentProgram);
        decompiler.setOptions(options);
        decompiler.openProgram(currentProgram);

        File manifest = new File(outDir, "manifest.tsv");
        try (PrintWriter manifestOut = new PrintWriter(new FileWriter(manifest))) {
            manifestOut.println("name\tentry\tbody_size\tdecompile_status\tfile");
            for (String name : TARGETS) {
                Function function = functions.get(name);
                if (function == null) {
                    manifestOut.printf("%s\t\t\tmissing\t%n", name);
                    println("missing target: " + name);
                    continue;
                }

                String safeEntry = function.getEntryPoint().toString();
                String baseName = safe(name + "_" + safeEntry);
                File cFile = new File(outDir, baseName + ".c");
                File asmFile = new File(outDir, baseName + ".asm.txt");

                String status = writeDecompile(decompiler, function, cFile);
                writeAssembly(function, asmFile);
                manifestOut.printf(
                    "%s\t%s\t%d\t%s\t%s%n",
                    name,
                    safeEntry,
                    function.getBody().getNumAddresses(),
                    status,
                    cFile.getName()
                );
                println("exported " + name + " at " + safeEntry + " status=" + status);
            }
        } finally {
            decompiler.dispose();
        }
    }

    private Map<String, Function> resolveTargets() {
        Map<String, Function> found = new LinkedHashMap<>();
        SymbolTable symbols = currentProgram.getSymbolTable();
        for (String name : TARGETS) {
            List<Symbol> matchingSymbols = symbols.getGlobalSymbols(name);
            if (matchingSymbols != null) {
                for (Symbol symbol : matchingSymbols) {
                    Function function = getFunctionAt(symbol.getAddress());
                    if (function == null) {
                        function = getFunctionContaining(symbol.getAddress());
                    }
                    if (function != null) {
                        found.put(name, function);
                        break;
                    }
                }
            }
            if (found.containsKey(name)) {
                continue;
            }

            FunctionIterator iter = currentProgram.getFunctionManager().getFunctions(true);
            while (iter.hasNext()) {
                Function function = iter.next();
                if (name.equals(function.getName())) {
                    found.put(name, function);
                    break;
                }
            }
        }
        return found;
    }

    private String writeDecompile(DecompInterface decompiler, Function function, File file) throws Exception {
        DecompileResults result = decompiler.decompileFunction(function, 120, monitor);
        String status = result.decompileCompleted() ? "ok" : result.getErrorMessage();
        try (PrintWriter out = new PrintWriter(new FileWriter(file))) {
            out.println("/*");
            out.println(" * Source: g-xTB binary, Ghidra headless decompile.");
            out.println(" * Function: " + function.getName() + " @ " + function.getEntryPoint());
            out.println(" * Status: " + status);
            out.println(" * Keep raw stack/decompiler labels as provenance only; production names should follow paper/SI.");
            out.println(" */");
            out.println();
            DecompiledFunction decompiled = result.getDecompiledFunction();
            if (decompiled != null && decompiled.getC() != null) {
                out.println(decompiled.getC());
            } else {
                out.println("/* no C markup emitted */");
            }
        }
        return status.replace('\t', ' ').replace('\n', ' ');
    }

    private void writeAssembly(Function function, File file) throws Exception {
        try (PrintWriter out = new PrintWriter(new FileWriter(file))) {
            out.println("# Source: g-xTB binary, Ghidra listing");
            out.println("# Function: " + function.getName() + " @ " + function.getEntryPoint());
            CodeUnitIterator units = currentProgram.getListing().getCodeUnits(function.getBody(), true);
            while (units.hasNext()) {
                CodeUnit unit = units.next();
                Address address = unit.getAddress();
                out.printf("%s:\t%s%n", address, unit.toString());
            }
        }
    }

    private static String safe(String text) {
        return text.replaceAll("[^A-Za-z0-9_.-]", "_");
    }
}
