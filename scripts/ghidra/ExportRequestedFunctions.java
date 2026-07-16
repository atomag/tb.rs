// Focused headless Ghidra export for one or more exact function names.
//
// Usage:
//   -postScript ExportRequestedFunctions.java OUT_DIR FUNCTION [FUNCTION ...]

// The first script argument is the output directory.  Every remaining argument
// is resolved as an exact global symbol/function name and exported as C plus a
// linear assembly listing.  Keeping this separate from the legacy hard-coded
// exporter makes recovery probes deterministic and cheap to rerun.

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
import java.util.Arrays;
import java.util.List;

public class ExportRequestedFunctions extends GhidraScript {
    @Override
    protected void run() throws Exception {
        String[] args = getScriptArgs();
        if (args.length < 2) {
            throw new IllegalArgumentException(
                "expected OUT_DIR followed by at least one exact function name"
            );
        }

        File outDir = new File(args[0]);
        if (!outDir.exists() && !outDir.mkdirs()) {
            throw new RuntimeException("failed to create output directory: " + outDir);
        }

        DecompInterface decompiler = new DecompInterface();
        DecompileOptions options = new DecompileOptions();
        options.grabFromProgram(currentProgram);
        decompiler.setOptions(options);
        decompiler.openProgram(currentProgram);

        File manifest = new File(outDir, "manifest.tsv");
        try (PrintWriter manifestOut = new PrintWriter(new FileWriter(manifest))) {
            manifestOut.println("name\tentry\tbody_size\tdecompile_status\tfile");
            for (String name : Arrays.copyOfRange(args, 1, args.length)) {
                Function function = resolveExact(name);
                if (function == null) {
                    manifestOut.printf("%s\t\t\tmissing\t%n", name);
                    println("missing target: " + name);
                    continue;
                }

                String baseName = safe(name + "_" + function.getEntryPoint());
                File cFile = new File(outDir, baseName + ".c");
                File asmFile = new File(outDir, baseName + ".asm.txt");
                String status = writeDecompile(decompiler, function, cFile);
                writeAssembly(function, asmFile);
                manifestOut.printf(
                    "%s\t%s\t%d\t%s\t%s%n",
                    name,
                    function.getEntryPoint(),
                    function.getBody().getNumAddresses(),
                    status,
                    cFile.getName()
                );
                println("exported " + name + " at " + function.getEntryPoint() + " status=" + status);
            }
        } finally {
            decompiler.dispose();
        }
    }

    private Function resolveExact(String name) {
        SymbolTable symbols = currentProgram.getSymbolTable();
        List<Symbol> matchingSymbols = symbols.getGlobalSymbols(name);
        if (matchingSymbols != null) {
            for (Symbol symbol : matchingSymbols) {
                Function function = getFunctionAt(symbol.getAddress());
                if (function == null) {
                    function = getFunctionContaining(symbol.getAddress());
                }
                if (function != null) {
                    return function;
                }
            }
        }

        FunctionIterator iter = currentProgram.getFunctionManager().getFunctions(true);
        while (iter.hasNext()) {
            Function function = iter.next();
            if (name.equals(function.getName())) {
                return function;
            }
        }
        return null;
    }

    private String writeDecompile(DecompInterface decompiler, Function function, File file)
            throws Exception {
        DecompileResults result = decompiler.decompileFunction(function, 300, monitor);
        String status = result.decompileCompleted() ? "ok" : result.getErrorMessage();
        try (PrintWriter out = new PrintWriter(new FileWriter(file))) {
            out.println("/* Function: " + function.getName() + " @ " + function.getEntryPoint());
            out.println(" * Source: released x86-64 g-xTB binary; Ghidra headless decompile.");
            out.println(" * Status: " + status);
            out.println(" */\n");
            DecompiledFunction decompiled = result.getDecompiledFunction();
            if (decompiled != null && decompiled.getC() != null) {
                out.println(decompiled.getC());
            } else {
                out.println("/* no C emitted */");
            }
        }
        return status.replace('\t', ' ').replace('\n', ' ');
    }

    private void writeAssembly(Function function, File file) throws Exception {
        try (PrintWriter out = new PrintWriter(new FileWriter(file))) {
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
